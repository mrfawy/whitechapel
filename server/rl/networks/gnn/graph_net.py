import torch
from torch import nn

from rl.networks.gnn.adjacency import RELATIONS, adjacency, edges
from rl.networks.gnn.attention_layer import AttentionLayer
from rl.networks.gnn.message_layer import MessageLayer

LAYERS = {"mean": MessageLayer, "attention": AttentionLayer}  # how a node combines its neighbours


class GraphNet(nn.Module):
    """Node features (+ globals) -> node embeddings (B, S + C, hidden).

    layer: "mean" (MessageLayer, each neighbour counts the same) or "attention"
    (AttentionLayer, GATv2: learned weights per neighbour)."""

    def __init__(
        self,
        spotFeatures: int,
        crossingFeatures: int,
        globalFeatures: int,
        hidden: int,
        layers: int,
        layer: str = "mean",
    ):
        super().__init__()
        self.S, self.C, A = adjacency()
        self.layer = layer
        # the links per relation, rebuilt from the board, not saved: sparse
        # averaging matrices for the mean layer, edge lists for attention
        for r in range(len(RELATIONS)):
            links = A[r].to_sparse() if layer == "mean" else edges()[r]
            self.register_buffer(f"A{r}", links, persistent=False)
        self.spotIn = nn.Sequential(nn.Linear(spotFeatures + globalFeatures, hidden), nn.ReLU())
        self.crossingIn = nn.Sequential(nn.Linear(crossingFeatures + globalFeatures, hidden), nn.ReLU())
        self.layers = nn.ModuleList(LAYERS[layer](hidden) for _ in range(layers))

    def forward(self, spots, crossings, globals_) -> torch.Tensor:
        def withGlobals(x):
            return torch.cat([x, globals_[:, None, :].expand(-1, x.shape[1], -1)], dim=2)

        h = torch.cat([self.spotIn(withGlobals(spots)), self.crossingIn(withGlobals(crossings))], dim=1)
        links = [getattr(self, f"A{r}") for r in range(len(RELATIONS))]
        for layer in self.layers:
            h = layer(h, links)
        return h
