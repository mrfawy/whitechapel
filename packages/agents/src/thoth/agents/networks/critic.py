from torch import nn

from thoth.agents.networks.mlp import mlp
from thoth.agents.networks.tensors import criticObservation, deviceOf, flatKeys, flatten, inputSize


class Critic(nn.Module):
    """The flat MLP critic: obs -> value, from the critic's input (its space:
    core/represented_side.py's `criticSpace`), the privileged part included
    when it has one (Whitechapel's police: the hidden truth). `keys`: the
    input's parts it reads, in order (`flatKeys`; None: the space's own)."""

    def __init__(self, observationSpace, hidden: int = 256, keys: tuple[str, ...] | None = None):
        super().__init__()
        self.keys = keys if keys is not None else flatKeys(observationSpace, None)
        self.net = mlp(inputSize(observationSpace, self.keys, privileged=True), 1, hidden)

    def forward(self, obs, **kwargs):
        return self.net(flatten(criticObservation(obs), self.keys, privileged=True, device=deviceOf(self)))
