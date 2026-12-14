from dataclasses import dataclass

from whitechapel.env.components.track.belief.particle_step import ParticleStep


@dataclass(frozen=True)
class MoveObservation:
    """Jack made a step of this kind; the police were on these crossings."""

    step: ParticleStep
    police: frozenset[str]
    movesLeftAfter: int
