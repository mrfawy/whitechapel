import json
from dataclasses import dataclass, field

from thoth.core.fingerprint import fingerprint
from thoth.core.game import Game
from thoth.core.seats import populationOf
from thoth.core.side import Side
from thoth.train.benchmark.benchmark import Benchmark
from thoth.train.benchmark.benchmark_log import BenchmarkLog
from thoth.train.benchmark.challenger import Challenger
from thoth.train.weighted_opponent import WeightedOpponent


@dataclass(frozen=True)
class ActivePool:
    """What a game's benchmark measures against now: each population's
    anchors (its config's) and the challengers of its log's latest record (no
    record: the anchors alone), and that record's place in the log (0: none)."""

    benchmark: Benchmark
    logRecord: int = 0
    challengers: dict[str, tuple[Challenger, ...]] = field(default_factory=dict)

    @classmethod
    def of(cls, benchmark: Benchmark) -> "ActivePool":
        """The benchmark's active pool, from its log as it is now."""
        promotions = BenchmarkLog(benchmark.game).promotions()
        if not promotions:
            return cls(benchmark)
        return cls(benchmark, len(promotions), promotions[-1].challengers)

    def challengersOf(self, game: Game, side: Side) -> tuple[Challenger, ...]:
        """The challengers in the pool an agent of `side` is measured against."""
        return self.challengers.get(populationOf(game, side).value, ())

    def members(self, game: Game, side: Side) -> tuple[WeightedOpponent, ...]:
        """The pool an agent of `side` is measured against: its anchors, then
        its challengers (a label two members share: ValueError)."""
        anchors = self.benchmark.anchorsOf(game, side)
        members = anchors + tuple(WeightedOpponent(c.agent) for c in self.challengersOf(game, side))
        labels = [member.label for member in members]
        if len(set(labels)) != len(labels):
            raise ValueError(f"{populationOf(game, side).value}'s pool has a label twice: {labels}")
        return members

    def seed(self, *, fresh: bool) -> int:
        """The first seed of its games: the benchmark's own, or a confirmation's."""
        return self.benchmark.freshSeed if fresh else self.benchmark.seed

    def fingerprint(self, game: Game, side: Side, *, fresh: bool) -> str:
        """What a score of an agent of `side` was measured on, in a few
        characters: its pool's members, their games and the seed, fresh or
        not. Another pool is another fingerprint."""
        pool = {
            "members": [member.text for member in self.members(game, side)],
            "games": self.benchmark.games,
            "seed": self.seed(fresh=fresh),
            "fresh": fresh,
        }
        return fingerprint(json.dumps(pool))
