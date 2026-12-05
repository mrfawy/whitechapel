from typing import cast

import torch
from torch import nn
from torch_geometric.nn import GATv2Conv

from agents.networks.gnn.adjacency import RELATIONS


class AttentionLayer(nn.Module):
    """One round of message passing with GATv2 attention (Brody et al., "How
    Attentive are Graph Attention Networks?", ICLR 2022; PyTorch Geometric's
    GATv2Conv) instead of an average: per kind of link, each node scores every
    neighbour from both their states and takes the softmax-weighted mix of their
    messages, in `heads` heads. Then, as in MessageLayer: own state plus the
    messages of each kind of link, residual and layer norm."""

    def __init__(self, hidden: int, heads: int = 4):
        super().__init__()
        if hidden % heads:
            raise ValueError(f"hidden ({hidden}) must be a multiple of heads ({heads})")
        self.own = nn.Linear(hidden, hidden)
        self.links = nn.ModuleList(
            GATv2Conv(hidden, hidden // heads, heads=heads, add_self_loops=False) for _ in RELATIONS
        )
        self.norm = nn.LayerNorm(hidden)

    def forward(self, h: torch.Tensor, links) -> torch.Tensor:
        m = self.own(h)
        for conv, edgeIndex in zip(self.links, links, strict=False):
            m = m + self.attend(cast(GATv2Conv, conv), h, edgeIndex)  # a ModuleList yields plain Modules
        return h + torch.relu(self.norm(m))

    @staticmethod
    def attend(conv: GATv2Conv, h: torch.Tensor, edgeIndex: torch.Tensor) -> torch.Tensor:
        """A PyG layer works on one graph: the batch becomes one graph of B
        boards, each board's nodes offset by its position in the batch."""
        B, N, H = h.shape
        offsets = torch.arange(B, device=h.device).view(1, B, 1) * N
        batched = (edgeIndex.unsqueeze(1) + offsets).reshape(2, -1)
        return conv(h.reshape(B * N, H), batched).view(B, N, -1)
