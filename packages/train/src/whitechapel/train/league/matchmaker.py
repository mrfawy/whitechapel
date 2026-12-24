import logging
from collections.abc import Iterator

from whitechapel.core.game import Game
from whitechapel.core.metrics import WIN
from whitechapel.core.side import Side
from whitechapel.train.league import match_seeds
from whitechapel.train.league.benchmark_result import BenchmarkResult
from whitechapel.train.league.equilibrium import Equilibrium
from whitechapel.train.league.league_config import LeagueConfig
from whitechapel.train.league.match_result import MatchResult
from whitechapel.train.league.match_totals import MatchTotals
from whitechapel.train.league.match_traces import BOOTSTRAP, MatchTraces
from whitechapel.train.league.mixes import inMix
from whitechapel.train.league.models import Player, Role
from whitechapel.train.league.progress import pool
from whitechapel.train.league.registry import Registry
from whitechapel.train.matches.match_job import MatchJob, inOrder
from whitechapel.train.matches.match_player import MatchPlayer
from whitechapel.train.tally import Tally

log = logging.getLogger(__name__)


class Matchmaker:
    """A league's evaluation matches (doc/rl-review.md R6.3), each recorded as
    soon as it's played, so an interrupted round plays only what's left: a match
    for every pair that hasn't met, more games where the equilibrium and the
    progress plots need them, the benchmarks', and a learner's probes. With
    the league's telemetry on, every match is traced, into its generation's
    trace (MatchTraces)."""

    def __init__(self, config: LeagueConfig, registry: Registry, game: Game, playMatches: MatchPlayer):
        self.config, self.registry, self.game, self.playMatches = config, registry, game, playMatches
        self.first, self.second = game.sides
        self.traces = MatchTraces(config.tracesFolder, game)

    def playMissing(self) -> None:
        """A match for every active pair that hasn't met, played in parallel."""
        jobs = {}
        for first in self.registry.population.players(self.first):
            for second in self.registry.population.players(self.second):
                if not self.registry.matches.has(first.id, second.id):
                    seed = match_seeds.matchSeed(first.id, second.id)
                    jobs[self._job(first.spec, second.spec, self.config.evalGames, seed)] = (first, second)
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
            for side in self.game.sides
        }
        pairs = [(first, second) for first in support[self.first] for second in support[self.second]]
        self._topUp(pairs, self.config.supportGames, "pairs in the Nash mix")

    def playPool(self) -> None:
        """More games for every active main against each player of its fixed
        pool (the other side's pool), up to `poolGames` each: its
        strength, the progress plots' main line, is measured on them."""
        pairs = []
        for side in self.game.sides:
            for main in self.registry.population.players(side):
                if main.role == Role.main:
                    pairs += [(main, o) if side == self.first else (o, main) for o in pool(self.registry, side)]
        self._topUp(pairs, self.config.poolGames, "mains against their fixed pool")

    def playBenchmarks(self) -> None:
        """Each side's benchmark against every active player of the other side it
        hasn't met, `poolGames` games each, recorded as each is played: its rate
        against any generation's Nash mix comes from these."""
        if self.config.poolGames <= 0:
            return
        for side in self.game.sides:
            name = self.config.side(side).benchmark
            if name is None:
                continue
            jobs = self._benchmarkJobs(side, name)
            if jobs:
                log.info(f"the {side.value} benchmark {name} against {len(jobs)} {side.opponent.value} players")
            for job, res in self._played(list(jobs)):
                opponent, wins = jobs[job], res.winsOf(side)
                self.registry.benchmarks.add(BenchmarkResult(side, name, opponent.id, res.games, wins, job.seed))
                log.info(f"  {name} vs {opponent.name}: {side.value} won {wins}/{res.games}")

    def probes(self, generation: int, side: Side, spec: str, opponents: list[Player]) -> dict[int, float]:
        """The win rates of `side`'s network `spec` against league players, by
        player id, over an evaluation match each (played in parallel)."""
        jobs = {}
        for o in opponents:
            specs = inOrder(side, self.first, spec, o.spec)
            jobs[self._job(*specs, self.config.evalGames, match_seeds.probeSeed(generation, o.id))] = o.id
        return {jobs[job]: res.rate(WIN, side) for job, res in self._played(list(jobs))}

    def _benchmarkJobs(self, side: Side, name: str) -> dict[MatchJob, Player]:
        """The benchmark's matches against the other side's active players it hasn't met."""
        met = {m.opponentId for m in self.registry.benchmarks.of(side, name)}
        return {
            self._job(
                *inOrder(side, self.first, name, o.spec), self.config.poolGames, match_seeds.benchmarkSeed(o.id)
            ): o
            for o in self.registry.population.players(side.opponent)
            if o.id not in met
        }

    def _topUp(self, pairs: list[tuple[Player, Player]], games: int, what: str) -> None:
        """Play each (first side, second side) pair up to `games` games in all,
        continuing its first match's seeds."""
        totals = MatchTotals(self.registry.matches.all())
        jobs = {}
        for first, second in pairs:
            done = totals.record(first.id, second.id).games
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
            wins, hits = res.winsOf(self.first), res.hits.get(metric, 0) if metric is not None else 0
            self.registry.matches.add(MatchResult(first.id, second.id, res.games, wins, hits, job.seed))
            met = f", {hits} {metric}" if metric is not None else ""
            log.info(f"  {first.name} vs {second.name}: {self.first.value} won {wins}/{res.games}{met}")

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
