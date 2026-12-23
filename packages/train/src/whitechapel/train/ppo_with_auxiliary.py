from dataclasses import fields
from typing import Any

from tianshou.algorithm.modelfree.ppo import PPO
from tianshou.data.types import LogpOldProtocol

from whitechapel.train.auxiliary_step import AuxiliaryStep
from whitechapel.train.auxiliary_training_stats import AuxiliaryTrainingStats


class PPOWithAuxiliary(PPO):
    """Tianshou's PPO for an actor with auxiliary heads (doc/auxiliary-heads.md):
    each update is PPO's own, unchanged, then the auxiliary step on the same
    decisions, in PPO's minibatch size. Its stats are PPO's with the step's
    measures."""

    def __init__(self, *, step: AuxiliaryStep, **ppo: Any):
        super().__init__(**ppo)
        self.auxiliaryStep = step

    def _update_with_batch(self, batch: LogpOldProtocol, batch_size: int | None, repeat: int) -> AuxiliaryTrainingStats:
        stats = super()._update_with_batch(batch, batch_size, repeat)
        measures = self.auxiliaryStep.run(batch, batch_size)
        return AuxiliaryTrainingStats(**{f.name: getattr(stats, f.name) for f in fields(stats)}, auxiliary=measures)
