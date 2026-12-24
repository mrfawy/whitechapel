"""A network that also learns what its side can't see (doc/auxiliary-heads.md):
the trainer finds it by its `auxiliaryLoss` and adds a training step for its
heads, without knowing what they predict. Its heads' weights are under
AUXILIARY_HEADS, so a checkpoint can tell them from the rest
(agents/checkpoint.py)."""

from collections.abc import Iterator
from typing import Any, Protocol, runtime_checkable

from torch import nn

from whitechapel.agents.networks.auxiliary_loss import AuxiliaryLoss

AUXILIARY_HEADS = "auxiliaryHeads"  # the heads' part of a network's weights (in trained weights: never renamed)


def isAuxiliaryWeight(name: str) -> bool:
    """Whether a weight of a network's state dict is one of its auxiliary heads'."""
    return name.startswith(AUXILIARY_HEADS + ".")


@runtime_checkable
class AuxiliaryLearner(Protocol):
    """An actor with auxiliary heads: obs -> (masked logits, state) as every actor,
    and the heads' loss on a batch of observations, whose privileged part holds
    the truth. Playing never calls `auxiliaryLoss`; `auxiliaryPredictions` is
    what the heads predict from the side's observation alone (a probe's question,
    `Policy.auxiliary`)."""

    def __call__(self, obs: Any, state: Any | None = None, info: Any | None = None) -> Any: ...

    def parameters(self) -> Iterator[nn.Parameter]: ...

    def auxiliaryLoss(self, obs: Any) -> AuxiliaryLoss: ...

    def auxiliaryPredictions(self, obs: Any) -> dict[str, Any]:
        """Each target's distribution over its nodes (a (B, nodes) tensor), by its name."""
        ...
