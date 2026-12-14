from dataclasses import dataclass

from whitechapel.agents.networks import NetworkSpec
from whitechapel.core.side import Side
from whitechapel.train.imitation.imitation_stage import ImitationStage


@dataclass(frozen=True)
class ImitationTask:
    """A new network copies a teacher: the stage (whom it copies, against
    whom, how much), the side it plays, its shape, and the seed of the
    teacher's recorded games and of its training."""

    stage: ImitationStage
    side: Side
    network: NetworkSpec
    seed: int

    @property
    def recording(self) -> tuple[ImitationStage, Side, int]:
        """What decides the teacher's recording: tasks alike in it can share one."""
        return self.stage, self.side, self.seed
