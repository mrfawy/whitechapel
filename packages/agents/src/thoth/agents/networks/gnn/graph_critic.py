import torch
from torch import nn

from thoth.agents.networks.gnn.aggregation import Aggregation
from thoth.agents.networks.gnn.graph_net import GraphNet
from thoth.agents.networks.gnn.graph_shape import GraphShape
from thoth.agents.networks.gnn.node_inputs import nodeInputs, nodeSizes, pool
from thoth.agents.networks.mlp import mlp
from thoth.agents.networks.tensors import criticObservation, deviceOf
from thoth.core.graph_spec import GraphSpec


class GraphCritic(nn.Module):
    """obs -> value, from the critic's input (core/represented_side.py's
    `criticSpace`) over the critic's graph: its privileged part too, when it has
    one (Whitechapel's police: the hidden truth). The
    value comes from the pooled nodes through one hidden layer (head width 0)
    or `headLayers` of the head width."""

    def __init__(
        self,
        observationSpace,
        graph: GraphSpec,
        shape: GraphShape = GraphShape(),
        aggregation: Aggregation = Aggregation.mean,
    ):
        super().__init__()
        self.graph = graph
        sizes = nodeSizes(observationSpace, graph, privileged=True)
        self.net = GraphNet(graph, sizes, shape.hidden, shape.layers, aggregation)
        pooled = 2 * shape.hidden + sizes[2]
        self.value = (
            mlp(pooled, 1, shape.headWidth, shape.headLayers)
            if shape.headWidth
            else nn.Sequential(nn.Linear(pooled, shape.hidden), nn.ReLU(), nn.Linear(shape.hidden, 1))
        )

    def forward(self, obs, **kwargs):
        nodes, globals_ = nodeInputs(criticObservation(obs), self.graph, privileged=True, device=deviceOf(self))
        h = self.net(nodes, globals_)
        return self.value(torch.cat([pool(h), globals_], dim=1))
