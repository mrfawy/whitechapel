from typing import Any

import torch
from torch import nn

from agents.networks.gnn.aggregation import Aggregation
from agents.networks.gnn.graph_net import GraphNet
from agents.networks.gnn.node_inputs import nodeInputs, nodeSizes, pool
from agents.networks.mlp import mlp
from agents.networks.tensors import MASKED, asTensor, deviceOf
from core.side import Side as AnySide
from rl.encoding import JACK_MOVE_KINDS
from rl.side import Side


class GraphActor(nn.Module):
    """obs -> masked logits, in the env's action order. Never reads `privileged`.

    One shared scorer per node type: Jack gets 3 scores per spot (normal, alley,
    coach) plus declare / stay silent from the pooled nodes; the police get 1 per
    crossing (move) and 2 per spot (search, arrest).

    head width 0: each node's scores are a linear function of its embedding
    (the pooled scores through one hidden layer); a head width gives every
    scorer `headLayers` hidden layers of it."""

    def __init__(
        self,
        observationSpace,
        side: AnySide,
        hidden: int = 64,
        layers: int = 0,
        aggregation: Aggregation = Aggregation.mean,
        headWidth: int = 0,
        headLayers: int = 2,
    ):
        super().__init__()
        self.side = Side(side.value)  # the graph heads are still Whitechapel's (packages step 2b)
        spot, crossing, glob = nodeSizes(observationSpace, privileged=False)
        self.net = GraphNet(spot, crossing, glob, hidden, layers, aggregation)

        def nodeScorer(outputs: int) -> nn.Module:
            return mlp(hidden, outputs, headWidth, headLayers) if headWidth else nn.Linear(hidden, outputs)

        if self.side == Side.jack:
            self.spotHead = nodeScorer(len(JACK_MOVE_KINDS))  # normal, alley, coach to this spot
            self.globalHead = (
                mlp(2 * hidden + glob, 2, headWidth, headLayers)
                if headWidth
                else nn.Sequential(nn.Linear(2 * hidden + glob, hidden), nn.ReLU(), nn.Linear(hidden, 2))
            )
        else:
            self.crossingHead = nodeScorer(1)  # move to this crossing
            self.spotHead = nodeScorer(2)  # search, arrest at this spot (PoliceActionKind)

    def forward(self, obs, state: Any | None = None, info: Any | None = None):
        device = deviceOf(self)
        spots, crossings, globals_ = nodeInputs(obs, privileged=False, device=device)
        h = self.net(spots, crossings, globals_)
        S = self.net.S
        hs, hc = h[:, :S], h[:, S:]
        perSpot = self.spotHead(hs).transpose(1, 2).flatten(1)  # (B, k*S): action kind-major
        if self.side == Side.jack:
            logits = torch.cat([perSpot, self.globalHead(torch.cat([pool(h), globals_], dim=1))], dim=1)
        else:
            logits = torch.cat([self.crossingHead(hc).squeeze(2), perSpot], dim=1)
        mask = asTensor(obs["action_mask"], device) > 0
        return logits.masked_fill(~mask, MASKED), state
