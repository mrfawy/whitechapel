from dataclasses import dataclass
from datetime import datetime

from thoth.train.benchmark.entrant import Entrant

Mixes = dict[str, dict[str, float]]  # each population's mix, by its side's value: each member's weight


@dataclass(frozen=True)
class BenchmarkVersion:
    """A version of a benchmark's members: its number (0 the anchors, one
    more with each promotion), when it was made, what its candidates came
    from (when given), the agents it added to each population (by its side's
    value), and once its members' matches are played, each population's mix
    (every member's weight, in the order they joined) with the first
    population's value (empty and None until then)."""

    number: int
    created: datetime
    source: str | None
    added: dict[str, tuple[Entrant, ...]]
    mixes: Mixes
    value: float | None

    @property
    def solved(self) -> bool:
        """Whether its mix is solved: what it measures against is fixed."""
        return self.value is not None

    def agentsOf(self, population: str) -> tuple[str, ...]:
        """The agents it added to the population, by its side's value."""
        return tuple(entrant.agent for entrant in self.added.get(population, ()))
