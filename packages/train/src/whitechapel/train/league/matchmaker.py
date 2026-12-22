import logging

from whitechapel.core.game import Game
from whitechapel.core.metrics import WIN
from whitechapel.core.population import Population, population, populationsOf
from whitechapel.train.league import match_seeds
from whitechapel.train.league.benchmark_result import BenchmarkResult
from whitechapel.train.league.benchmark_totals import BenchmarkTotals
from whitechapel.train.league.equilibrium import Equilibrium
from whitechapel.train.league.league_config import LeagueConfig
from whitechapel.train.league.match_result import MatchResult
from whitechapel.train.league.match_totals import MatchTotals
from whitechapel.train.league.mixes import inMix
from whitechapel.train.league.models import Player
from whitechapel.train.league.registry import Registry
from whitechapel.train.matches.game_cell import GameCell
from whitechapel.train.matches.kept_games import KeptGames
from whitechapel.train.matches.match_job import MatchJob, seated, seatings, shareOf
from whitechapel.train.matches.match_player import MatchPlayer
from whitechapel.train.matches.precision_rule import PrecisionRule
from whitechapel.train.matches.shared_games import SharedGames, decided

log = logging.getLogger(__name__)


class Matchmaker:
    """A league's evaluation matches (doc/rl-review.md R6.3), each recorded as
    soon as it's played, so an interrupted round plays only what's left. None
    has a fixed count: a pair plays a batch at a time until its win rate is
    precise enough, or a cap (the precision rule, train/matches/precision_rule.py):
    every pair for its cell of the table, a pair in the Nash mix to a tighter
    precision, each benchmark against each opponent, a main exploiter's probes
    and checks.

    A pair is two players who play each other: one of each population in an
    asymmetric game, two of its one population in a symmetric game. Its games
    are seated as `seatings` says: an asymmetric pair one way, a symmetric pair
    both ways round on the same seeds, each batch split between them."""

    def __init__(self, config: LeagueConfig, registry: Registry, game: Game, playMatches: MatchPlayer):
        self.config, self.registry, self.game, self.playMatches = config, registry, game, playMatches
        self.populations = populationsOf(game)

    def playCells(self) -> None:
        """Every active pair until its cell of the table is precise enough (a
        new pair plays its first games here), continuing the pair's seeds."""
        active = {p.name: self.registry.players.all(p) for p in self.populations}
        self._measure(self._pairs(active), self.config.cellRule, "the table's cells")

    def playSupport(self, equilibrium: Equilibrium) -> None:
        """More games for every pair of players in the Nash mix, until the
        tighter precision of the support: the mix and the ratings are solved on
        those cells. The games continue the pair's seeds. (A generation resumed
        in the middle of this goes on from the table as it then stands.)"""
        support = {
            p.name: [q for q in self.registry.players.all(p) if inMix(equilibrium.weights[p.name].get(q.id, 0.0))]
            for p in self.populations
        }
        self._measure(self._pairs(support), self.config.supportRule, "pairs in the Nash mix")

    def playBenchmarks(self) -> None:
        """Each population's benchmark against every active opponent, until its
        rate against each is as precise as the support's, recorded as each match
        is played: its rate against any generation's Nash mix comes from these."""
        for players in self.populations:
            name = self.config.of(players).benchmark
            if name is not None:
                self._measureBenchmark(players, name)

    def probes(self, generation: int, players: Population, spec: str, opponents: list[Player]) -> dict[int, float]:
        """The win rates of the population's network `spec` against league
        players, by player id, each until it is as precise as a cell of the
        table (the probes against several opponents played together)."""
        tests = [self._probe(generation, players, spec, o) for o in opponents]
        answers = decided(KeptGames(self.game, self.playMatches, self.config.envs), tests, self.config.cellRule)
        return {o.id: answer.candidate.rate for o, answer in zip(opponents, answers, strict=True)}

    def _probe(self, generation: int, players: Population, spec: str, opponent: Player) -> SharedGames:
        """A probe's games against one opponent: from each seating, on the same seeds."""
        seed = match_seeds.probeSeed(generation, opponent.id)
        cells = [GameCell(opponent.spec, first, 1.0, seed) for first in seatings(self.game, players)]
        return SharedGames((spec,), tuple(cells))

    def play(self, jobs: dict[MatchJob, tuple[Player, Player]]) -> None:
        """Play the matches in parallel (each job's players in seat order),
        recording each as soon as it's played, with the games that met the game's
        own metric (its first after "win"; none if it has none: the registry
        keeps one count)."""
        metric = next((m for m in self.game.metrics if m != WIN), None)
        for job, res in self.playMatches(self.game, list(jobs), self.config.envs):
            first, second = jobs[job]
            wins, hits = res.winsOf(self.game.sides[0]), res.hits.get(metric, 0) if metric is not None else 0
            self.registry.matches.add(MatchResult(first.id, second.id, res.games, wins, hits, job.seed))
            met = f", {hits} {metric}" if metric is not None else ""
            log.info(f"  {first.name} vs {second.name}: the first seat won {wins}/{res.games}{met}")

    def _pairs(self, players: dict[str, list[Player]]) -> list[tuple[Player, Player]]:
        """Every pair of these players (by population name) who play each other, once."""
        first = self.populations[0]
        mine, theirs = players[first.name], players[first.opponents(self.game).name]
        if self.game.symmetric:
            return [(a, b) for i, a in enumerate(mine) for b in mine[i + 1 :]]
        return [(a, b) for a in mine for b in theirs]

    def _measure(self, pairs: list[tuple[Player, Player]], rule: PrecisionRule, what: str) -> None:
        """Play the pairs a batch at a time until each is precise by `rule`."""
        while jobs := self._nextBatch(pairs, rule):
            log.info(f"{len(jobs)} matches for {what}")
            self.play(jobs)

    def _nextBatch(
        self, pairs: list[tuple[Player, Player]], rule: PrecisionRule
    ) -> dict[MatchJob, tuple[Player, Player]]:
        """Each pair's next batch, none for a pair already precise: each seating
        its share, going on from that seating's games."""
        totals = MatchTotals(self.registry.matches.all())
        jobs = {}
        for one, other in pairs:
            games = rule.more(totals.record(one.id, other.id))
            ways = seatings(self.game, population(self.game, one.population))
            seed = match_seeds.matchSeed(one.id, other.id)
            for i, first in enumerate(ways):
                firstPlayer, secondPlayer = seated(one, other, mineFirst=first)
                share = shareOf(games, len(ways), i)
                done = totals.pairs.get((firstPlayer.id, secondPlayer.id), (0, 0.0))[0]
                if share:
                    jobs[MatchJob(firstPlayer.spec, secondPlayer.spec, share, seed + done)] = (
                        firstPlayer,
                        secondPlayer,
                    )
        return jobs

    def _measureBenchmark(self, players: Population, name: str) -> None:
        """The population's benchmark against its opponents' active players, a
        batch at a time until each rate is precise by the support's rule."""
        while jobs := self._benchmarkBatch(players, name):
            log.info(f"the {players.name} benchmark {name}: {len(jobs)} matches against its opponents")
            for job, res in self.playMatches(self.game, list(jobs), self.config.envs):
                opponent, first = jobs[job]
                wins = res.winsOf(self.game.sides[0 if first else 1])
                result = BenchmarkResult(players, name, opponent.id, res.games, wins, job.seed, first)
                self.registry.benchmarks.add(result)
                log.info(f"  {name} vs {opponent.name}: won {wins}/{res.games}")

    def _benchmarkBatch(self, players: Population, name: str) -> dict[MatchJob, tuple[Player, bool]]:
        """The benchmark's next batch against each opponent not yet precise."""
        totals = BenchmarkTotals(self.registry.benchmarks.of(players, name))
        ways = seatings(self.game, players)
        jobs = {}
        for o in self.registry.players.all(players.opponents(self.game)):
            games = self.config.supportRule.more(totals.record(o.id))
            for i, first in enumerate(ways):
                share = shareOf(games, len(ways), i)
                if share:
                    seed = match_seeds.benchmarkSeed(o.id) + totals.played(o.id, benchmarkFirst=first)
                    jobs[MatchJob(*seated(name, o.spec, mineFirst=first), share, seed)] = (o, first)
        return jobs
