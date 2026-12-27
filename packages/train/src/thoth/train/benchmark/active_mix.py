from dataclasses import dataclass

from thoth.core.game import Game
from thoth.core.seats import populationOf, populations, rivalOf
from thoth.core.side import Side
from thoth.train import nash
from thoth.train.benchmark.benchmark import Benchmark
from thoth.train.benchmark.benchmark_store import BenchmarkStore
from thoth.train.benchmark.benchmark_version import Mixes
from thoth.train.benchmark.contestant import Contestant
from thoth.train.benchmark.result_table import Pair, ResultTable
from thoth.train.weighted_opponent import WeightedOpponent

EVEN = 0.5  # a member's rate against itself
WEIGHT_DIGITS = 4  # a mix's weights to a ten-thousandth: finer is the solver's rounding


@dataclass(frozen=True)
class ActiveMix:
    """What a game's benchmark measures against now: its latest version's
    members (its anchors, then the agents each version added, in the order
    they joined), the table of every game, and the version's mixes, solved
    once its members' table is complete (`missingPairs`: the ruler plays them)
    and fixed from then on: the Nash equilibrium of the members' table
    (train/nash.py), a mix of each population's members, and its value, the
    first population's win rate when both play their mix."""

    game: Game
    benchmark: Benchmark
    members: dict[str, tuple[str, ...]]
    table: ResultTable
    version: int
    mixes: Mixes
    value: float | None

    @classmethod
    def of(cls, game: Game, store: BenchmarkStore) -> "ActiveMix":
        """The benchmark's latest version as its store holds it."""
        latest = store.latest()
        return cls(game, store.benchmark, store.members(), store.table(), latest.number, latest.mixes, latest.value)

    def contestants(self, population: Side) -> list[Contestant]:
        return [Contestant(population.value, agent) for agent in self.members[population.value]]

    def missingPairs(self) -> list[Pair]:
        """The pairs of rival members short of a match (`games` games between
        them, either way round), each once, by the order they joined."""
        first = populations(self.game)[0]
        missing: dict[frozenset[Contestant], Pair] = {}
        for player in self.contestants(first):
            for opponent in self.contestants(rivalOf(self.game, first)):
                if player != opponent and self.table.record(player, opponent).games < self.benchmark.games:
                    missing.setdefault(frozenset((player, opponent)), (player, opponent))
        return list(missing.values())

    @property
    def solved(self) -> bool:
        """Whether the version's mix is solved: what agents are measured against."""
        return self.value is not None

    def equilibrium(self) -> tuple[Mixes, float]:
        """Each population's mix (every member's weight) and the first
        population's value, solved from the members' table (every pair played)."""
        first = populations(self.game)[0]
        rows, columns = self.contestants(first), self.contestants(rivalOf(self.game, first))
        wins = [[self.rate(row, column) for column in columns] for row in rows]
        rowMix, columnMix, value = nash.solve(wins)
        mixes = {columns[0].side: _weights(columns, columnMix)}
        mixes[first.value] = _weights(rows, rowMix)  # a symmetric game's one population: the rows' mix
        return mixes, float(value)

    def rate(self, player: Contestant, opponent: Contestant) -> float:
        """The player's rate against the opponent in the table (against itself: even)."""
        if player == opponent:
            return EVEN
        record = self.table.record(player, opponent)
        if not record.games:
            raise ValueError(f"{player.agent} and {opponent.agent} have no match in the table yet")
        return record.rate

    def weights(self, population: Side) -> dict[str, float]:
        """The population's mix: each member's weight."""
        self._solvedValue()
        return self.mixes[population.value]

    def opponents(self, side: Side) -> tuple[WeightedOpponent, ...]:
        """What an agent of `side` is measured against: its rival population's
        members of weight, each with its weight, in the order they joined."""
        mix = self.weights(self.rivalPopulation(side))
        return tuple(WeightedOpponent(agent, weight) for agent, weight in mix.items() if weight > 0)

    def rivalPopulation(self, side: Side) -> Side:
        """The population an agent of `side` plays against: the other side's, a symmetric game's one."""
        return populationOf(self.game, rivalOf(self.game, side))

    def bar(self, side: Side) -> float:
        """What an agent of `side` beats the mix past: the win rate its own
        population's mix gets against the rival's (one half in a symmetric game)."""
        value = self._solvedValue()
        return value if populationOf(self.game, side) == populations(self.game)[0] else 1.0 - value

    def _solvedValue(self) -> float:
        """The version's value, once its mix is solved (before: ValueError)."""
        if self.value is None:
            raise ValueError(f"version {self.version}'s mix is not solved yet: its members' matches come first")
        return self.value


def _weights(contestants: list[Contestant], mix) -> dict[str, float]:
    return {
        contestant.agent: round(float(weight), WEIGHT_DIGITS)
        for contestant, weight in zip(contestants, mix, strict=True)
    }
