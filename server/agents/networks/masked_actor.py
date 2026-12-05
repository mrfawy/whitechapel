from typing import Any

from torch import nn

from agents.networks.mlp import mlp
from agents.networks.tensors import MASKED, asTensor, deviceOf, flatten, inputSize


class MaskedActor(nn.Module):
    """The flat MLP actor: obs -> masked logits. Never reads the privileged part."""

    def __init__(self, observationSpace, actions: int, hidden: int = 256):
        super().__init__()
        self.net = mlp(inputSize(observationSpace), actions, hidden)

    def forward(self, obs, state: Any | None = None, info: Any | None = None):
        device = deviceOf(self)
        logits = self.net(flatten(obs, privileged=False, device=device))
        mask = asTensor(obs["action_mask"], device) > 0
        return logits.masked_fill(~mask, MASKED), state
