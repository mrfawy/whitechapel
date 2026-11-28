from dataclasses import dataclass
from typing import FrozenSet

from components.track.belief.ParticleStep import ParticleStep


@dataclass(frozen=True)
class MoveObs:
    """Jack made a step of this kind; the police were on these crossings."""

    step: ParticleStep
    police: FrozenSet[str]
    movesLeftAfter: int
