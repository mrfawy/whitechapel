from dataclasses import dataclass

from whitechapel.core.population import Population
from whitechapel.train.league.models import Role


@dataclass(frozen=True)
class LearnerSlot:
    """One learner's run in a generation: the generation, the learner's population and its role."""

    generation: int
    population: Population
    role: Role
