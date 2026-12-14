from dataclasses import dataclass

from whitechapel.core.side import Side
from whitechapel.train.league.models import Role


@dataclass(frozen=True)
class LearnerSlot:
    """One learner's run in a generation: the generation, the learner's side and its role."""

    generation: int
    side: Side
    role: Role
