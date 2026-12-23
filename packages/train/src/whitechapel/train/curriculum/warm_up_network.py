from dataclasses import dataclass, field

from whitechapel.agents.networks import NetworkSpec
from whitechapel.train.auxiliary_config import AuxiliaryConfig


@dataclass(frozen=True)
class WarmUpNetwork:
    """What the warm-up makes for a side: the new network's shape, and the
    settings of its auxiliary heads' loss (doc/auxiliary-heads.md), which count
    only when the shape turns the heads on."""

    network: NetworkSpec
    auxiliary: AuxiliaryConfig = field(default_factory=AuxiliaryConfig)
