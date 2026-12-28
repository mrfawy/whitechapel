from dataclasses import dataclass

from thoth.core.game import Game
from thoth.core.seats import populationOf, populations, rivalOf
from thoth.core.side import Side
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
    and fixed from then on.

    A population's mix weights each member by how hard it is for the rival
    population's best member: the member's win rate against it (the
    weighting of prioritized fictitious self-play, AlphaStar's league). A
    member the best always beats has no weight, and one that still finds its
    weak spots keeps its share, so an agent measured against the mix faces
    the old members that matter as well as the best. A population's best
    member is the one of the highest worst match, its lowest rate against the
    rival population: a high score against one opponent it trained against
    can't make it the best."""

    game: Game
    benchmark: Benchmark
    members: dict[str, tuple[str, ...]]
    table: ResultTable
    version: int
    mixes: Mixes

    @classmethod
    def of(cls, game: Game, store: BenchmarkStore) -> "ActiveMix":
        """The benchmark's latest version as its store holds it."""
        latest = store.latest()
        return cls(game, store.benchmark, store.members(), store.table(), latest.number, latest.mixes)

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
        return bool(self.mixes)

    def hardnessMixes(self) -> Mixes:
        """Each population's mix, every member's weight, from the members' table
        (every pair played): its win rate against the rival population's best
        member, as a share of all of theirs; a population none of whose members
        ever beats that best is its own best alone."""
        return {population.value: self._hardnessMix(population) for population in populations(self.game)}

    def best(self, population: Side) -> Contestant:
        """The population's best member: the one of the highest worst match; of
        equals, the one of the higher mean rate, then the earlier to join."""
        return max(self.contestants(population), key=lambda member: (self.worstMatch(member), self.meanRate(member)))

    def worstMatch(self, member: Contestant) -> float:
        """The member's lowest rate against the rival population's other members
        (even, when it has none)."""
        hardest = self.hardest(member)
        return self.rate(member, hardest) if hardest is not None else EVEN

    def hardest(self, member: Contestant) -> Contestant | None:
        """The rival member it does worst against (of equals, the earlier to
        join; None: it has no rival member)."""
        return min(self._rivals(member), key=lambda rival: self.rate(member, rival), default=None)

    def meanRate(self, member: Contestant) -> float:
        """The member's mean rate against the rival population's other members
        (even, when it has none)."""
        rates = self._rates(member)
        return sum(rates) / len(rates) if rates else EVEN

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
        if not self.solved:
            raise ValueError(f"version {self.version}'s mix is not solved yet: its members' matches come first")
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
        """What an agent of `side` beats the mix past: its own population's best
        member's rate against the mix it is measured against, the mix weighted
        by how hard each member is for that best."""
        best, rival = self.best(populationOf(self.game, side)), self.rivalPopulation(side)
        weights = self.weights(rival)
        rates = {agent: self.rate(best, Contestant(rival.value, agent)) for agent in weights}
        return sum(weight * rates[agent] for agent, weight in weights.items()) / sum(weights.values())

    def _rates(self, member: Contestant) -> list[float]:
        """The member's rate against each of the rival population's other members."""
        return [self.rate(member, rival) for rival in self._rivals(member)]

    def _rivals(self, member: Contestant) -> list[Contestant]:
        """The rival population's members but itself."""
        rivals = self.contestants(self.rivalPopulation(self.game.side(member.side)))
        return [rival for rival in rivals if rival != member]

    def _hardnessMix(self, population: Side) -> dict[str, float]:
        """The population's members weighted by their rates against the rival population's best."""
        members, best = self.contestants(population), self.best(self.rivalPopulation(population))
        hardness = {member: self.rate(member, best) for member in members}
        total = sum(hardness.values())
        if not total:
            own = self.best(population)
            return {member.agent: float(member == own) for member in members}
        return {member.agent: round(rate / total, WEIGHT_DIGITS) for member, rate in hardness.items()}
