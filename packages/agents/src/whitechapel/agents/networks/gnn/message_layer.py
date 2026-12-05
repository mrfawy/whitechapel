import torch
from torch import nn

from whitechapel.agents.networks.gnn.adjacency import neighbourMean


class MessageLayer(nn.Module):
    """One round of message passing: own state plus the average over each kind of
    link, each with its own weights; residual and layer norm."""

    def __init__(self, hidden: int, relations: int):
        super().__init__()
        self.own = nn.Linear(hidden, hidden)
        self.links = nn.ModuleList(nn.Linear(hidden, hidden, bias=False) for _ in range(relations))
        self.norm = nn.LayerNorm(hidden)

    def forward(self, h: torch.Tensor, links) -> torch.Tensor:
        m = self.own(h)
        for weights, A in zip(self.links, links, strict=False):
            m = m + weights(neighbourMean(A, h))
        return h + torch.relu(self.norm(m))
