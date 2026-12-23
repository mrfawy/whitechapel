from dataclasses import dataclass
from typing import ClassVar

from whitechapel.core.option import option


@dataclass(frozen=True)
class PPOConfig:
    """PPO's settings (Tianshou 2.0). Each run records them in TensorBoard and
    in its checkpoints' meta; each is an option of the training command, and a
    league's `[<side>.ppo]` table."""

    table: ClassVar[str] = "ppo"  # its table in a league's config file (side_options.py)

    learningRate: float = option(default=3e-4, helpText="PPO's step size (Adam): how far each update moves the network")
    gaeLambda: float = option(default=0.95, helpText="generalised advantage estimation's lambda")
    clip: float = option(default=0.2, helpText="how far one update may move the policy's probabilities")
    entropy: float = option(default=0.01, helpText="weight of the entropy bonus (exploration)")
    valueWeight: float = option(default=0.5, helpText="weight of the critic's loss")
    maxGradNorm: float = option(default=0.5, helpText="gradients clipped to this norm")
    buffer: int = option(
        default=4096, helpText="decisions the replay buffer holds, over all envs (at least collect-steps)"
    )
    collectSteps: int = option(default=2048, helpText="decisions collected before each update")
    repetitions: int = option(default=4, helpText="passes over the collected decisions per update")
    batchSize: int = option(default=256, helpText="decisions per gradient step")

    def __post_init__(self):
        if self.buffer < self.collectSteps:
            raise ValueError(
                f"the buffer ({self.buffer} decisions) holds less than an update collects ({self.collectSteps}): "
                "raise buffer with collect-steps"
            )
