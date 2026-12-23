from dataclasses import dataclass
from typing import ClassVar

from whitechapel.core.option import option


@dataclass(frozen=True)
class AuxiliaryConfig:
    """The auxiliary step's settings (doc/auxiliary-heads.md): after each PPO
    update of a learner whose actor has auxiliary heads, `passes` passes over
    the same decisions, in PPO's minibatches, each step on `weight` times the
    heads' loss plus `cloneWeight` times the KL from the policy before the step
    (the guard: shaping what the network knows doesn't move what it plays).
    A learner without heads takes no step. Each run records them in its
    checkpoints' meta; each is an option of the training command, and a
    league's `[<side>.auxiliary]` table."""

    table: ClassVar[str] = "auxiliary"  # its options' prefix, its table in a config file

    passes: int = option(
        default=2,
        helpText="passes of the auxiliary step over each update's decisions: half of PPO's 4, so it doesn't "
        "dominate (every update brings new games)",
    )
    learningRate: float = option(
        default=3e-4,
        helpText="the auxiliary step's own Adam's step size: PPO's default, gentle since it shares the network",
    )
    weight: float = option(default=1.0, helpText="weight of the auxiliary targets' loss, as much as the guard")
    cloneWeight: float = option(
        default=1.0,
        helpText="weight of the guard, the KL from the policy before the step: Phasic Policy Gradient's value",
    )

    def __post_init__(self):
        if min(self.passes, self.learningRate, self.weight, self.cloneWeight) < 0:
            raise ValueError(f"the auxiliary step's settings are 0 or more: {self}")
