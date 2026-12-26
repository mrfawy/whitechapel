from dataclasses import dataclass

from thoth.core.representation_names import RepresentationNames
from thoth.core.reward_settings import RewardSettings


@dataclass(frozen=True)
class EnvSettings:
    """What a learner's env is, besides who plays it: its episode (one of the
    game's), a fixed seed to replay one game every episode (None: a new game
    each), its rewards (None: the game's defaults), and the representations
    the learner's networks read (the game's own by default)."""

    episode: str
    fixedSeed: int | None = None
    rewards: RewardSettings | None = None
    representations: RepresentationNames = RepresentationNames()
