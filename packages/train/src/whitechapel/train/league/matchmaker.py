import logging

from whitechapel.core.game import Game
from whitechapel.core.metrics import WIN
from whitechapel.core.population import Population, population, populationsOf
from whitechapel.train.league import match_seeds
from whitechapel.train.league.benchmark_result import BenchmarkResult
from whitechapel.train.league.equilibrium import Equilibrium
from whitechapel.train.league.league_config import LeagueConfig
from whitechapel.train.league.match_result import MatchResult
from whitechapel.train.league.match_totals import MatchTotals
from whitechapel.train.league.mixes import inMix
from whitechapel.train.league.models import Player, Role
from whitechapel.train.league.progress import pool
from whitechapel.train.league.registry import Registry
from whitechapel.train.matches.match_job import MatchJob, seated, seatings, shareOf
from whitechapel.train.matches.match_player import MatchPlayer
from whitechapel.train.tally import Tally

log = logging.getLogger(__name__)


class Matchmaker:
    """A league's evaluation matches (doc/rl-review.md R6.3), each recorded as
    soon as it's played, so an interrupted round plays only what's left: a match
    for every pair that hasn't met, more games where the equilibrium and the
    progress plots need them, the benchmarks', and a learner's probes.

    A pair is two players who play each other: one of each population in an
    asymmetric game, two of its one population in a symmetric game. Its games
    are seated as `seatings` says: an asymmetric pair one way, a symmetric pair
    both ways round on the same seeds, its games split between them."""

    def __init__(self, config: LeagueConfig, registry: Registry, game: Game, playMatches: MatchPlayer):
        self.config, self.registry, self.game, self.playMatches = config, registry, game, playMatches
        self.populations = populationsOf(game)

    def playMissing(self) -> None:
        """A match for every active pair that hasn't met, played in parallel."""
        totals = MatchTotals(self.registry.matches.all())
        active = {p.name: self.registry.players.all(p) for p in self.populations}
        unmet = [(a, b) for a, b in self._pairs(active) if not totals.record(a.id, b.id).games]
        self._topUp(unmet, self.config.evalGames, "pairs that haven't met")

    def playSupport(self, equilibrium: Equilibrium) -> None:
        """More games for every pair of players in the Nash mix, up to
        `supportGames` each: the mix and the ratings are solved on those cells,
        and a 20-game match leaves each of them ±20 points uncertain. The extra
        games continue the pair's seeds. (A generation resumed in the middle of
        this tops up from the table as it then stands.)"""
        support = {
            p.name: [q for q in self.registry.players.all(p) if inMix(equilibrium.weights[p.name].get(q.id, 0.0))]
            for p in self.populations
        }
        self._topUp(self._pairs(support), self.config.supportGames, "pairs in the Nash mix")

    def playPool(self) -> None:
        """More games for every active main against each player of its fixed pool
        (its opponents' pool), up to `poolGames` each: its strength, the progress
        plots' main line, is measured on them."""
        pairs = []
        for players in self.populations:
            fixed = pool(self.game, self.registry, players)
            for main in self.registry.players.all(players):
                if main.role == Role.main:
                    pairs += [(main, o) for o in fixed]
        self._topUp(pairs, self.config.poolGames, "mains against their fixed pool")

    def playBenchmarks(self) -> None:
        """Each population's benchmark against every active opponent it hasn't
        met, `poolGames` games each, recorded as each is played: its rate against
        any generation's Nash mix comes from these."""
        if self.config.poolGames <= 0:
            return
        for players in self.populations:
            name = self.config.of(players).benchmark
            if name is None:
                continue
            jobs = self._benchmarkJobs(players, name)
            if jobs:
                log.info(f"the {players.name} benchmark {name}: {len(jobs)} matches against its opponents")
            for job, res in self.playMatches(self.game, list(jobs), self.config.envs):
                opponent, first = jobs[job]
                wins = res.winsOf(self.game.sides[0 if first else 1])
                result = BenchmarkResult(players, name, opponent.id, res.games, wins, job.seed, first)
                self.registry.benchmarks.add(result)
                log.info(f"  {name} vs {opponent.name}: won {wins}/{res.games}")

    def probes(self, generation: int, players: Population, spec: str, opponents: list[Player]) -> dict[int, float]:
        """The win rates of the population's network `spec` against league
        players, by player id, over an evaluation match each (played in parallel)."""
        jobs: dict[MatchJob, tuple[int, bool]] = {}
        ways = seatings(self.game, players)
        for o in opponents:
            seed = match_seeds.probeSeed(generation, o.id)
            for i, first in enumerate(ways):
                games = shareOf(self.config.evalGames, len(ways), i)
                jobs[MatchJob(*seated(spec, o.spec, mineFirst=first), games, seed)] = (o.id, first)
        played: dict[int, Tally] = {}
        mine: dict[int, float] = {}
        for job, res in self.playMatches(self.game, list(jobs), self.config.envs):
            opponentId, first = jobs[job]
            played[opponentId] = played.get(opponentId, Tally()) + res
            mine[opponentId] = mine.get(opponentId, 0.0) + res.winsOf(self.game.sides[0 if first else 1])
        return {opponentId: mine[opponentId] / tally.games for opponentId, tally in played.items()}

    def _pairs(self, players: dict[str, list[Player]]) -> list[tuple[Player, Player]]:
        """Every pair of these players (by population name) who play each other, once."""
        first = self.populations[0]
        mine, theirs = players[first.name], players[first.opponents(self.game).name]
        if self.game.symmetric:
            return [(a, b) for i, a in enumerate(mine) for b in mine[i + 1 :]]
        return [(a, b) for a in mine for b in theirs]

    def _benchmarkJobs(self, players: Population, name: str) -> dict[MatchJob, tuple[Player, bool]]:
        """The benchmark's matches against its opponents' active players, for the seatings not played yet."""
        met = {(m.opponentId, m.benchmarkFirst) for m in self.registry.benchmarks.of(players, name)}
        ways = seatings(self.game, players)
        jobs = {}
        for o in self.registry.players.all(players.opponents(self.game)):
            seed = match_seeds.benchmarkSeed(o.id)
            for i, first in enumerate(ways):
                if (o.id, first) not in met:
                    games = shareOf(self.config.poolGames, len(ways), i)
                    jobs[MatchJob(*seated(name, o.spec, mineFirst=first), games, seed)] = (o, first)
        return jobs

    def _topUp(self, pairs: list[tuple[Player, Player]], games: int, what: str) -> None:
        """Play each pair up to `games` games in all, each seating its share,
        continuing the pair's seeds."""
        totals = MatchTotals(self.registry.matches.all())
        jobs = {}
        for one, other in pairs:
            ways = seatings(self.game, population(self.game, one.population))
            seed = match_seeds.matchSeed(one.id, other.id)
            for i, first in enumerate(ways):
                firstPlayer, secondPlayer = seated(one, other, mineFirst=first)
                done = totals.pairs.get((firstPlayer.id, secondPlayer.id), (0, 0.0))[0]
                share = shareOf(games, len(ways), i)
                if done < share:
                    jobs[MatchJob(firstPlayer.spec, secondPlayer.spec, share - done, seed + done)] = (
                        firstPlayer,
                        secondPlayer,
                    )
        if jobs:
            log.info(f"{len(jobs)} matches for the {what}")
        self._record(jobs)

    def _record(self, jobs: dict[MatchJob, tuple[Player, Player]]) -> None:
        """Play the matches in parallel, recording each as soon as it's played,
        with the games that met the game's own metric (its first after "win";
        none if it has none: the registry keeps one count)."""
        metric = next((m for m in self.game.metrics if m != WIN), None)
        for job, res in self.playMatches(self.game, list(jobs), self.config.envs):
            first, second = jobs[job]
            wins, hits = res.winsOf(self.game.sides[0]), res.hits.get(metric, 0) if metric is not None else 0
            self.registry.matches.add(MatchResult(first.id, second.id, res.games, wins, hits, job.seed))
            met = f", {hits} {metric}" if metric is not None else ""
            log.info(f"  {first.name} vs {second.name}: the first seat won {wins}/{res.games}{met}")
