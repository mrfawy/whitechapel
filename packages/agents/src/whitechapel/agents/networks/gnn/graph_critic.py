import torch
from torch import nn

from whitechapel.agents.networks.gnn.aggregation import Aggregation
from whitechapel.agents.networks.gnn.graph_net import GraphNet
from whitechapel.agents.networks.gnn.node_inputs import nodeInputs, nodeSizes, pool
from whitechapel.agents.networks.mlp import mlp
from whitechapel.agents.networks.tensors import deviceOf
from whitechapel.core.graph_spec import GraphSpec


class GraphCritic(nn.Module):
    """obs -> value. A critic also reads the privileged truth, when its side's
    observation has it (Whitechapel: the police's). The
    value comes from the pooled nodes through one hidden layer (head width 0)
    or `headLayers` of the head width."""

    def __init__(
        self,
        observationSpace,
        graph: GraphSpec,
        hidden: int = 64,
        layers: int = 0,
        aggregation: Aggregation = Aggregation.mean,
        headWidth: int = 0,
        headLayers: int = 2,
    ):
        super().__init__()
        self.graph = graph
        features, counts, glob = nodeSizes(observationSpace, graph, privileged=True)
        self.net = GraphNet(graph, features, counts, glob, hidden, layers, aggregation)
        pooled = 2 * hidden + glob
        self.value = (
            mlp(pooled, 1, headWidth, headLayers)
            if headWidth
            else nn.Sequential(nn.Linear(pooled, hidden), nn.ReLU(), nn.Linear(hidden, 1))
        )

    def forward(self, obs, **kwargs):
        nodes, globals_ = nodeInputs(obs, self.graph, privileged=True, device=deviceOf(self))
        h = self.net(nodes, globals_)
        return self.value(torch.cat([pool(h), globals_], dim=1))
