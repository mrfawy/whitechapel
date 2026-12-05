import torch
from torch import nn

from agents.networks.gnn.aggregation import Aggregation
from agents.networks.gnn.graph_net import GraphNet
from agents.networks.gnn.node_inputs import nodeInputs, nodeSizes, pool
from agents.networks.mlp import mlp
from agents.networks.tensors import deviceOf


class GraphCritic(nn.Module):
    """obs -> value. The police critic also reads the privileged truth. The
    value comes from the pooled nodes through one hidden layer (head width 0)
    or `headLayers` of the head width."""

    def __init__(
        self,
        observationSpace,
        hidden: int = 64,
        layers: int = 0,
        aggregation: Aggregation = Aggregation.mean,
        headWidth: int = 0,
        headLayers: int = 2,
    ):
        super().__init__()
        spot, crossing, glob = nodeSizes(observationSpace, privileged=True)
        self.net = GraphNet(spot, crossing, glob, hidden, layers, aggregation)
        pooled = 2 * hidden + glob
        self.value = (
            mlp(pooled, 1, headWidth, headLayers)
            if headWidth
            else nn.Sequential(nn.Linear(pooled, hidden), nn.ReLU(), nn.Linear(hidden, 1))
        )

    def forward(self, obs, **kwargs):
        spots, crossings, globals_ = nodeInputs(obs, privileged=True, device=deviceOf(self))
        h = self.net(spots, crossings, globals_)
        return self.value(torch.cat([pool(h), globals_], dim=1))
