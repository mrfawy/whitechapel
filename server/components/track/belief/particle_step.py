from enum import Enum


class ParticleStep(Enum):
    """One step of a particle. A coach ride is two steps with different rules."""

    NORMAL = "normal"
    ALLEY = "alley"
    COACH_FIRST = "coach_first"  # needs a second leg that doesn't come back
    COACH_SECOND = "coach_second"  # can't return to where the coach started
