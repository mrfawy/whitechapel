import math
from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class AuxiliaryLoss:
    """What a network with auxiliary heads (auxiliary_learner.py) answers on a
    batch of observations: the loss to train its heads by, and what to log.

    total: the targets' losses summed, with gradients, to step on.
    logits: the actor's masked logits from the same pass, so the trainer's guard
      on the policy needs no second one.
    parts: each target's loss by its name, the mean -log p of the truth over the
      observations where it is known (a target known nowhere in the batch has
      none)."""

    total: torch.Tensor
    logits: torch.Tensor
    parts: dict[str, float]

    @property
    def oneOfN(self) -> dict[str, float]:
        """Each target's accuracy as "one of N": exp of its mean -log p of the
        truth, as if the network were sure the truth is one of N nodes, equally."""
        return {name: math.exp(loss) for name, loss in self.parts.items()}
