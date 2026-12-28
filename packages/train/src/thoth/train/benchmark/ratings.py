import math
from dataclasses import dataclass

from thoth.core.game import Game
from thoth.core.seats import populations
from thoth.train.benchmark.benchmark import Benchmark
from thoth.train.benchmark.benchmark_store import BenchmarkStore
from thoth.train.benchmark.contestant import Contestant
from thoth.train.benchmark.rating_fit import RatingFit
from thoth.train.benchmark.result_table import ResultTable
from thoth.train.estimate import Estimate

ELO = 400 / math.log(10)  # Elo's scale: 400 points for odds of ten to one


@dataclass(frozen=True)
class Ratings:
    """Every agent of a benchmark's table rated from all its games at once:
    Bradley-Terry by maximum likelihood (the model Elo approximates, on Elo's
    scale), with its noise from the fit, `pinned` at 0 so the scale stays
    where it is as the table grows. They describe how strong each agent is;
    they decide nothing (the mix's score does)."""

    pinned: Contestant
    ratings: dict[Contestant, Estimate]

    @classmethod
    def of(cls, game: Game, store: BenchmarkStore) -> "Ratings":
        """The ratings of the benchmark's table as its store holds it now, its
        first anchor (of its first population, in a two-sided game) pinned."""
        return cls.ofTable(game, store.benchmark, store.table())

    @classmethod
    def ofTable(cls, game: Game, benchmark: Benchmark, table: ResultTable) -> "Ratings":
        """The ratings of a benchmark's table, its first anchor (of its first population) pinned."""
        first = populations(game)[0]
        return cls.fitted(table, Contestant(first.value, benchmark.anchorsOf(first)[0]))

    @classmethod
    def fitted(cls, table: ResultTable, pinned: Contestant) -> "Ratings":
        """The table's agents rated, `pinned` at 0 (an empty table: the pinned one alone)."""
        agents = [pinned, *(agent for agent in table.contestants() if agent != pinned)]
        values, variances = RatingFit(agents, table).solved()
        fitted = zip(agents, values, variances, strict=True)
        return cls(pinned, {agent: Estimate(ELO * value, ELO * ELO * variance) for agent, value, variance in fitted})

    def rating(self, agent: Contestant) -> Estimate | None:
        """The agent's rating; None if it has no game in the table."""
        return self.ratings.get(agent)

    def best(self) -> list[tuple[Contestant, Estimate]]:
        """Every agent with its rating, best first."""
        return sorted(self.ratings.items(), key=lambda item: -item[1].value)

    def lines(self) -> list[str]:
        """Each agent's rating with its noise, best first."""
        return [
            f"{rating.value:7.0f} ±{rating.margin:4.0f}  {agent.side} {agent.agent}" for agent, rating in self.best()
        ]
