from typing import Any

from torch import nn

from whitechapel.agents.networks.mlp import mlp
from whitechapel.agents.networks.tensors import MASKED, asTensor, deviceOf, flatKeys, flatten, inputSize
from whitechapel.core.observation_keys import ACTION_MASK


class MaskedActor(nn.Module):
    """The flat MLP actor: obs -> masked logits. Never reads the privileged part.
    `keys`: the observation's parts it reads, in order (`flatKeys`; None: the space's own)."""

    def __init__(self, observationSpace, actions: int, hidden: int = 256, keys: tuple[str, ...] | None = None):
        super().__init__()
        self.keys = keys if keys is not None else flatKeys(observationSpace, None)
        self.net = mlp(inputSize(observationSpace, self.keys), actions, hidden)

    def forward(self, obs, state: Any | None = None, info: Any | None = None):
        device = deviceOf(self)
        logits = self.net(flatten(obs, self.keys, privileged=False, device=device))
        mask = asTensor(obs[ACTION_MASK], device) > 0
        return logits.masked_fill(~mask, MASKED), state
