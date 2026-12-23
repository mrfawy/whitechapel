from typing import Any

import torch
from torch import nn

from whitechapel.agents.networks.gnn.aggregation import Aggregation
from whitechapel.agents.networks.gnn.graph_net import GraphNet
from whitechapel.agents.networks.gnn.graph_shape import GraphShape
from whitechapel.agents.networks.gnn.node_inputs import nodeInputs, nodeSizes, pool
from whitechapel.agents.networks.mlp import mlp
from whitechapel.agents.networks.tensors import MASKED, asTensor, deviceOf
from whitechapel.core.graph_spec import GraphSpec
from whitechapel.core.observation_keys import ACTION_MASK


class GraphActor(nn.Module):
    """obs -> masked logits, in the env's action order. Never reads `privileged`.

    One shared scorer per head (`<node type>Head`, a name in trained weights)
    turns each node's embedding into the scores of the actions that point at
    it; the graph's global actions come from the pooled nodes and the globals
    (`globalHead`). Whitechapel: Jack's 3 per spot plus declare / stay silent,
    the police's 1 per crossing and 2 per spot (env/rl/graph.py).

    head width 0: each node's scores are a linear function of its embedding
    (the global scores through one hidden layer); a head width gives every
    scorer `headLayers` hidden layers of it."""

    def __init__(
        self,
        observationSpace,
        graph: GraphSpec,
        actions: int,
        shape: GraphShape = GraphShape(),
        aggregation: Aggregation = Aggregation.mean,
    ):
        super().__init__()
        self.graph = graph
        sizes = nodeSizes(observationSpace, graph, privileged=False)
        _, counts, glob = sizes
        nodes = dict(zip((t.name for t in graph.nodeTypes), counts, strict=True))
        scored = sum(head.actions * nodes[head.nodeType] for head in graph.heads) + graph.globalActions
        if scored != actions:
            raise ValueError(f"the graph's heads score {scored} actions; the side has {actions}")
        self.net = GraphNet(graph, sizes, shape.hidden, shape.layers, aggregation)
        hidden, headWidth, headLayers = shape.hidden, shape.headWidth, shape.headLayers

        def nodeScorer(outputs: int) -> nn.Module:
            return mlp(hidden, outputs, headWidth, headLayers) if headWidth else nn.Linear(hidden, outputs)

        for head in graph.heads:
            setattr(self, f"{head.nodeType}Head", nodeScorer(head.actions))
        if graph.globalActions:
            self.globalHead = (
                mlp(2 * hidden + glob, graph.globalActions, headWidth, headLayers)
                if headWidth
                else nn.Sequential(
                    nn.Linear(2 * hidden + glob, hidden), nn.ReLU(), nn.Linear(hidden, graph.globalActions)
                )
            )

    def forward(self, obs, state: Any | None = None, info: Any | None = None):
        nodes, globals_ = nodeInputs(obs, self.graph, privileged=False, device=deviceOf(self))
        h = self.net(nodes, globals_)
        return self._maskedLogits(obs, h, globals_), state

    def _maskedLogits(self, obs, h: torch.Tensor, globals_: torch.Tensor) -> torch.Tensor:
        """The actions' logits from the node embeddings `h`, the illegal ones masked."""
        byType = self.net.byType(h)
        # (B, k * nodes) per head: action kind-major
        scores = [
            getattr(self, f"{head.nodeType}Head")(byType[head.nodeType]).transpose(1, 2).flatten(1)
            for head in self.graph.heads
        ]
        if self.graph.globalActions:
            scores.append(self.globalHead(torch.cat([pool(h), globals_], dim=1)))
        logits = torch.cat(scores, dim=1)
        mask = asTensor(obs[ACTION_MASK], h.device) > 0
        return logits.masked_fill(~mask, MASKED)
