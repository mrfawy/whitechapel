from dataclasses import dataclass

from whitechapel.core.reward_settings import RewardSettings


@dataclass(frozen=True)
class EnvSettings:
    """What a learner's env is, besides who plays it: its episode (one of the
    game's), a fixed seed to replay one game every episode (None: a new game
    each), and its rewards (None: the game's defaults)."""

    episode: str
    fixedSeed: int | None = None
    rewards: RewardSettings | None = None
