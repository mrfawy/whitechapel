from dataclasses import dataclass, field

from tianshou.algorithm.modelfree.a2c import A2CTrainingStats

AUXILIARY = "auxiliary"  # the measures' part of an update's stats, in TensorBoard: update/auxiliary/<name>


@dataclass(kw_only=True)
class AuxiliaryTrainingStats(A2CTrainingStats):
    """An update's stats of PPO with the auxiliary step (ppo_with_auxiliary.py):
    PPO's, and the step's measures by name (auxiliary_step.py), which Tianshou's
    logger writes next to PPO's losses, as update/auxiliary/<name>."""

    auxiliary: dict[str, float] = field(default_factory=dict)

    def get_loss_stats_dict(self) -> dict[str, float]:
        """PPO's losses and the step's measures, each a number (Tianshou's
        trainer keeps a moving average of each)."""
        losses = {name: value for name, value in super().get_loss_stats_dict().items() if name != AUXILIARY}
        return losses | {f"{AUXILIARY}/{name}": value for name, value in self.auxiliary.items()}
