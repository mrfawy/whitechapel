from typing import Any, Optional

from torch import nn

from rl.networks.mlp import mlp
from rl.networks.tensors import MASKED, asTensor, flatten, inputSize


class MaskedActor(nn.Module):
    """The flat MLP actor: obs -> masked logits. Never reads the privileged part."""

    def __init__(self, observationSpace, actions: int, hidden: int = 256):
        super().__init__()
        self.net = mlp(inputSize(observationSpace), actions, hidden)

    def forward(self, obs, state: Optional[Any] = None, info: Optional[Any] = None):
        logits = self.net(flatten(obs, privileged=False))
        mask = asTensor(obs["action_mask"]) > 0
        return logits.masked_fill(~mask, MASKED), state
