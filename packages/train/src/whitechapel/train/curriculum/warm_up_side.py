from dataclasses import dataclass, field

from whitechapel.agents.networks import NetworkSpec
from whitechapel.core.reward_settings import RewardSettings
from whitechapel.train.auxiliary_config import AuxiliaryConfig
from whitechapel.train.imitate_config import ImitateConfig


@dataclass(frozen=True)
class WarmUpSide:
    """What the warm-up makes for a side: the new network's shape, what it
    copies (its `[<side>.imitate]` table: the teacher and the most rounds), the
    settings of its auxiliary heads' loss (doc/auxiliary-heads.md), which count
    only when the shape turns the heads on, and the rewards its critic's returns
    follow (None: the game's)."""

    network: NetworkSpec
    imitate: ImitateConfig = field(default_factory=ImitateConfig)
    auxiliary: AuxiliaryConfig = field(default_factory=AuxiliaryConfig)
    rewards: RewardSettings | None = None
