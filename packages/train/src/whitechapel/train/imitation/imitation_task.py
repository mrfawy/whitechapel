from dataclasses import dataclass, field

from whitechapel.agents.networks import NetworkSpec
from whitechapel.core.side import Side
from whitechapel.train.auxiliary_config import AuxiliaryConfig
from whitechapel.train.imitation.imitation_stage import ImitationStage


@dataclass(frozen=True)
class ImitationTask:
    """A new network copies a teacher: the stage (whom it copies, against
    whom, how much), the side it plays, its shape, the seed of the teacher's
    recorded games and of its training, and the settings of its auxiliary
    heads' loss (counted only when its shape has heads)."""

    stage: ImitationStage
    side: Side
    network: NetworkSpec
    seed: int
    auxiliary: AuxiliaryConfig = field(default_factory=AuxiliaryConfig)  # for a network with heads

    @property
    def recording(self) -> tuple[ImitationStage, Side, int]:
        """What decides the teacher's recording: tasks alike in it can share one."""
        return self.stage, self.side, self.seed
