import itertools
import logging
from collections import Counter
from collections.abc import Callable, Iterator

from thoth.core.game import Game
from thoth.core.metrics import WIN
from thoth.core.seats import playsAs, populations, rivalOf, seatsOf
from thoth.core.side import Side
from thoth.train.evaluation_matches import chunks, gameShares
from thoth.train.league import match_seeds
from thoth.train.league.benchmark_result import BenchmarkResult
from thoth.train.league.equilibrium import Equilibrium
from thoth.train.league.league_config import LeagueConfig
from thoth.train.league.match_result import MatchResult
from thoth.train.league.match_totals import MatchTotals
from thoth.train.league.match_traces import BOOTSTRAP, MatchTraces
from thoth.train.league.mixes import inMix
from thoth.train.league.models import Player, Role
from thoth.train.league.progress import pool
from thoth.train.league.registry import Registry
from thoth.train.matches.match_job import MatchJob, inOrder
from thoth.train.matches.match_player import MatchPlayer
from thoth.train.tally import Tally
from thoth.train.win_record import WinRecord

log = logging.getLogger(__name__)


class Matchmaker:
    """A league's evaluation matches, each recorded as
    soon as it's played, so an interrupted round plays only what's left: a match
    for every pair that hasn't met, more games where the equilibrium and the
    progress plots need them, the benchmarks', and a learner's probes. With
    the league's telemetry on, every match is traced, into its generation's
    trace (MatchTraces).

    A pair plays in its seats (`seatings`): in a two-sided game the first
    side's player first, every game; in a symmetric game each player first in
    turn, the games shared between the two seatings, each recorded as its own
    match."""

    def __init__(self, config: LeagueConfig, registry: Registry, game: Game, playMatches: MatchPlayer):
        self.config, self.registry, self.game, self.playMatches = config, registry, game, playMatches
        self.first, self.second = game.sides
        self.populations = populations(game)
        self.traces = MatchTraces(config.tracesFolder, game)

    def playMissing(self) -> None:
        """A match for every active pair that hasn't met (in each of its seatings), played in parallel."""
        players = {side: self.registry.population.players(side) for side in self.populations}
        jobs = {}
        for first, second, games in self.seatings(self._pairs(players), self.config.evalGames):
            if not self.registry.matches.has(first.id, second.id):
                seed = match_seeds.matchSeed(first.id, second.id)
                jobs[self._job(first.spec, second.spec, games, seed)] = (first, second)
        self._record(jobs)

    def playSupport(self, equilibrium: Equilibrium) -> None:
        """More games for every pair of players in the Nash mix, up to
        `supportGames` each: the mix and the ratings are solved on those cells,
        and a 20-game match leaves each of them ±20 points uncertain. The extra
        games continue the pair's first match's seeds. (A generation resumed in
        the middle of this tops up from the table as it then stands.)"""
        support = {
            side: [
                p
                for p in self.registry.population.players(side)
                if inMix(equilibrium.weights[side.value].get(p.id, 0.0))
            ]
            for side in self.populations
        }
        self._topUp(self.seatings(self._pairs(support), self.config.supportGames), "pairs in the Nash mix")

    def playPool(self) -> None:
        """More games for every active main against each player of its fixed
        pool (its rivals' pool), up to `poolGames` each: its
        strength, the progress plots' main line, is measured on them."""
        pairs = []
        for side in self.populations:
            for main in self.registry.population.players(side):
                if main.role == Role.main:
                    pairs += [(main, o) for o in pool(self.game, self.registry, side)]
        self._topUp(self.seatings(pairs, self.config.poolGames), "mains against their fixed pool")

    def playBenchmarks(self) -> None:
        """Each side's benchmark against every active player of its rivals it
        hasn't met, `poolGames` games each (in either seat, in a symmetric
        game), recorded as each is played: its rate against any generation's
        Nash mix comes from these."""
        if self.config.poolGames <= 0:
            return
        for side in self.populations:
            name = self.config.side(side).benchmark
            if name is None:
                continue
            opponents = self._unmet(side, name)
            if opponents:
                log.info(
                    f"the {side.value} benchmark {name} against {len(opponents)} {self._rival(side).value} players"
                )
            for opponent, record, seed in self._seated(
                side, name, opponents, self.config.poolGames, match_seeds.benchmarkSeed
            ):
                self.registry.benchmarks.add(BenchmarkResult(side, name, opponent.id, record.games, record.wins, seed))
                log.info(f"  {name} vs {opponent.name}: {side.value} won {record.wins:g}/{record.games}")

    def probes(self, generation: int, side: Side, spec: str, opponents: list[Player]) -> dict[int, float]:
        """The win rates of `side`'s network `spec` against league players, by
        player id, over an evaluation match each (played in parallel; in
        either seat, in a symmetric game)."""

        def seed(opponentId: int) -> int:
            return match_seeds.probeSeed(generation, opponentId)

        played = self._seated(side, spec, opponents, self.config.evalGames, seed)
        return {opponent.id: record.rate for opponent, record, _ in played}

    def seatings(self, pairs: list[tuple[Player, Player]], games: int) -> list[tuple[Player, Player, int]]:
        """Each pair's matches as (the first side's player, the second's,
        games), one per way the two can sit (`playsAs`): in a two-sided game
        one, every game; in a symmetric game two, the games shared as evenly as
        whole games allow (the pair's first player first), a seating given none
        left out."""
        seatings = []
        for one, other in pairs:
            seated = [(first, second) for first, second in ((one, other), (other, one)) if self._sits(first, second)]
            shares = gameShares(games, [1.0] * len(seated))
            seatings += [(first, second, n) for (first, second), n in zip(seated, shares, strict=True) if n > 0]
        return seatings

    def _sits(self, first: Player, second: Player) -> bool:
        """Whether `first` can play the game's first side and `second` its second."""
        return playsAs(self.game, first.side, self.first) and playsAs(self.game, second.side, self.second)

    def _pairs(self, players: dict[Side, list[Player]]) -> list[tuple[Player, Player]]:
        """Every pair of these players who meet: each of the first population's
        with each of its rivals' (a symmetric game's: each two of its one)."""
        first = self.populations[0]
        if self.game.symmetric:
            return list(itertools.combinations(players[first], 2))
        return list(itertools.product(players[first], players[self._rival(first)]))

    def _unmet(self, side: Side, name: str) -> list[Player]:
        """The rivals' active players the side's benchmark `name` hasn't met."""
        met = {m.opponentId for m in self.registry.benchmarks.of(side, name)}
        return [o for o in self.registry.population.players(self._rival(side)) if o.id not in met]

    def _seated(
        self, side: Side, spec: str, opponents: list[Player], games: int, seeds: Callable[[int], int]
    ) -> Iterator[tuple[Player, WinRecord, int]]:
        """`spec` playing `side` (either seat of a symmetric game, the games
        shared) against each opponent, `games` games each from the seed
        `seeds(opponent id)` on; each opponent's record (from `spec`'s side) and
        first seed once all its matches are played, as they finish."""
        seats = seatsOf(self.game, side)
        jobs: dict[MatchJob, tuple[Player, Side]] = {}
        for o in opponents:
            for seat, (offset, count) in zip(seats, chunks(games, len(seats)), strict=False):
                specs = inOrder(seat, self.first, spec, o.spec)
                jobs[self._job(*specs, count, seeds(o.id) + offset)] = (o, seat)
        left = Counter(o.id for o, _ in jobs.values())
        records: dict[int, WinRecord] = {}
        for job, res in self._played(list(jobs)):
            opponent, seat = jobs[job]
            records[opponent.id] = records.get(opponent.id, WinRecord(0, 0)) + res.record(WIN, seat)
            left[opponent.id] -= 1
            if left[opponent.id] == 0:
                yield opponent, records[opponent.id], seeds(opponent.id)

    def _rival(self, side: Side) -> Side:
        return rivalOf(self.game, side)

    def _topUp(self, seatings: list[tuple[Player, Player, int]], what: str) -> None:
        """Play each seating (first side, second side, games) up to its games in
        all, continuing its first match's seeds."""
        totals = MatchTotals(self.registry.matches.all())
        jobs = {}
        for first, second, games in seatings:
            done = totals.seated(first.id, second.id)
            if done < games:
                seed = match_seeds.matchSeed(first.id, second.id) + done
                jobs[self._job(first.spec, second.spec, games - done, seed)] = (first, second)
        if jobs:
            log.info(f"more games for the {len(jobs)} {what} that need them")
        self._record(jobs)

    def _record(self, jobs: dict[MatchJob, tuple[Player, Player]]) -> None:
        """Play the matches in parallel, recording each as soon as it's played,
        with the games that met the game's own metric (its first after "win";
        none if it has none: the registry keeps one count)."""
        metric = next((m for m in self.game.metrics if m != WIN), None)
        for job, res in self._played(list(jobs)):
            first, second = jobs[job]
            wins, hits = res.scoreOf(self.first), res.hits.get(metric, 0) if metric is not None else 0
            self.registry.matches.add(MatchResult(first.id, second.id, res.games, wins, hits, job.seed))
            met = f", {hits} {metric}" if metric is not None else ""
            log.info(f"  {first.name} vs {second.name}: {self.first.value} won {wins:g}/{res.games}{met}")

    def _job(self, firstSpec: str, secondSpec: str, games: int, seed: int) -> MatchJob:
        """A match to play, traced when the league's telemetry is on."""
        return MatchJob(firstSpec, secondSpec, games, seed, traced=self.config.telemetry)

    def _played(self, jobs: list[MatchJob]) -> Iterator[tuple[MatchJob, Tally]]:
        """The matches played in parallel, each yielded as it finishes with its
        games counted, its trace (if traced) added to its generation's first."""
        for job, played in self.playMatches(self.game, jobs, self.config.envs):
            if played.trace is not None:
                self.traces.add(self._generation(), played.trace)
            yield job, played.tally

    def _generation(self) -> int:
        """The generation under way; 0 before the first (the bootstrap)."""
        generation = self.registry.generations.unfinished()
        return generation.id if generation is not None else BOOTSTRAP
