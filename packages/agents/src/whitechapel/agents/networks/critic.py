from torch import nn

from whitechapel.agents.networks.mlp import mlp
from whitechapel.agents.networks.tensors import deviceOf, flatKeys, flatten, inputSize


class Critic(nn.Module):
    """The flat MLP critic: obs -> value. Uses the privileged hidden truth when the
    side has it (police). `keys`: the observation's parts it reads, in order
    (`flatKeys`; None: the space's own)."""

    def __init__(self, observationSpace, hidden: int = 256, keys: tuple[str, ...] | None = None):
        super().__init__()
        self.keys = keys if keys is not None else flatKeys(observationSpace, None)
        self.net = mlp(inputSize(observationSpace, self.keys, privileged=True), 1, hidden)

    def forward(self, obs, **kwargs):
        return self.net(flatten(obs, self.keys, privileged=True, device=deviceOf(self)))
