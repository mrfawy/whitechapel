import torch
from torch import nn

from rl.networks.gnn.aggregation import Aggregation
from rl.networks.gnn.graph_net import GraphNet
from rl.networks.gnn.node_inputs import nodeInputs, nodeSizes, pool
from rl.networks.mlp import mlp


class GraphCritic(nn.Module):
    """obs -> value. The police critic also reads the privileged truth. The
    value comes from the pooled nodes through one hidden layer (head 0) or
    two of the head width."""

    def __init__(
        self,
        observationSpace,
        hidden: int = 64,
        layers: int = 0,
        aggregation: Aggregation = Aggregation.mean,
        head: int = 0,
    ):
        super().__init__()
        spot, crossing, glob = nodeSizes(observationSpace, privileged=True)
        self.net = GraphNet(spot, crossing, glob, hidden, layers, aggregation)
        pooled = 2 * hidden + glob
        self.value = (
            mlp(pooled, 1, head) if head else nn.Sequential(nn.Linear(pooled, hidden), nn.ReLU(), nn.Linear(hidden, 1))
        )

    def forward(self, obs, **kwargs):
        spots, crossings, globals_ = nodeInputs(obs, privileged=True)
        h = self.net(spots, crossings, globals_)
        return self.value(torch.cat([pool(h), globals_], dim=1))
