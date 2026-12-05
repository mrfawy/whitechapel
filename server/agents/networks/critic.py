from torch import nn

from agents.networks.mlp import mlp
from agents.networks.tensors import deviceOf, flatten, inputSize


class Critic(nn.Module):
    """The flat MLP critic: obs -> value. Uses the privileged hidden truth when the
    side has it (police)."""

    def __init__(self, observationSpace, hidden: int = 256):
        super().__init__()
        self.net = mlp(inputSize(observationSpace, privileged=True), 1, hidden)

    def forward(self, obs, **kwargs):
        return self.net(flatten(obs, privileged=True, device=deviceOf(self)))
