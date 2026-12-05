import torch
from torch import nn

from agents.networks.gnn.adjacency import RELATIONS, adjacency, edges
from agents.networks.gnn.aggregation import Aggregation
from agents.networks.gnn.attention_layer import AttentionLayer
from agents.networks.gnn.message_layer import MessageLayer

LAYERS = {Aggregation.mean: MessageLayer, Aggregation.attention: AttentionLayer}


class GraphNet(nn.Module):
    """Node features (+ globals) -> node embeddings (B, S + C, hidden).

    aggregation: how a node combines its neighbours (Aggregation: the mean,
    or GATv2 attention)."""

    def __init__(
        self,
        spotFeatures: int,
        crossingFeatures: int,
        globalFeatures: int,
        hidden: int,
        layers: int,
        aggregation: Aggregation = Aggregation.mean,
    ):
        super().__init__()
        self.S, self.C, A = adjacency()
        # the links per relation, rebuilt from the board, not saved: sparse
        # averaging matrices for the mean layer, edge lists for attention
        for r in range(len(RELATIONS)):
            links = A[r].to_sparse() if aggregation == Aggregation.mean else edges()[r]
            self.register_buffer(f"A{r}", links, persistent=False)
        self.spotIn = nn.Sequential(nn.Linear(spotFeatures + globalFeatures, hidden), nn.ReLU())
        self.crossingIn = nn.Sequential(nn.Linear(crossingFeatures + globalFeatures, hidden), nn.ReLU())
        self.layers = nn.ModuleList(LAYERS[aggregation](hidden) for _ in range(layers))

    def forward(self, spots, crossings, globals_) -> torch.Tensor:
        def withGlobals(x):
            return torch.cat([x, globals_[:, None, :].expand(-1, x.shape[1], -1)], dim=2)

        h = torch.cat([self.spotIn(withGlobals(spots)), self.crossingIn(withGlobals(crossings))], dim=1)
        links = [getattr(self, f"A{r}") for r in range(len(RELATIONS))]
        for layer in self.layers:
            h = layer(h, links)
        return h
