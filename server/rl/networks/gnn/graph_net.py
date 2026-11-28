import torch
from torch import nn

from rl.networks.gnn.adjacency import RELATIONS, adjacency
from rl.networks.gnn.message_layer import MessageLayer


class GraphNet(nn.Module):
    """Node features (+ globals) -> node embeddings (B, S + C, hidden)."""

    def __init__(self, spotFeatures: int, crossingFeatures: int, globalFeatures: int, hidden: int, layers: int):
        super().__init__()
        self.S, self.C, A = adjacency()
        # one sparse matrix per relation, rebuilt from the board, not saved
        for r in range(len(RELATIONS)):
            self.register_buffer(f"A{r}", A[r].to_sparse(), persistent=False)
        self.spotIn = nn.Sequential(nn.Linear(spotFeatures + globalFeatures, hidden), nn.ReLU())
        self.crossingIn = nn.Sequential(nn.Linear(crossingFeatures + globalFeatures, hidden), nn.ReLU())
        self.layers = nn.ModuleList(MessageLayer(hidden) for _ in range(layers))

    def forward(self, spots, crossings, globals_) -> torch.Tensor:
        def withGlobals(x):
            return torch.cat([x, globals_[:, None, :].expand(-1, x.shape[1], -1)], dim=2)

        h = torch.cat([self.spotIn(withGlobals(spots)), self.crossingIn(withGlobals(crossings))], dim=1)
        links = [getattr(self, f"A{r}") for r in range(len(RELATIONS))]
        for layer in self.layers:
            h = layer(h, links)
        return h
