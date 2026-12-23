import torch
from torch import nn

PRIOR_FLOOR = 1e-6  # a prior of 0 counts as this: its log stays finite, and the head can still overrule it


class AuxiliaryHead(nn.Module):
    """One auxiliary target's head (doc/auxiliary-heads.md): the node embeddings
    of its node type -> a log-distribution over those nodes, where the truth is.

    Each node's score is a linear function of its embedding, and with a prior
    (the game's own guess, one of the node's features) plus a learned multiple
    of the prior's log: score(n) = f(h_n) + priorWeight * log(prior_n), so the
    head starts from the prior's distribution and learns how the truth departs
    from it; priorWeight (starting at 1) lets it lean on the prior less where
    the prior misleads."""

    def __init__(self, hidden: int, *, prior: bool):
        super().__init__()
        self.score = nn.Linear(hidden, 1)
        self.priorWeight = nn.Parameter(torch.ones(())) if prior else None

    def forward(self, h: torch.Tensor, prior: torch.Tensor | None) -> torch.Tensor:
        """(B, nodes) log-probabilities from the (B, nodes, hidden) embeddings and the (B, nodes) prior."""
        scores = self.score(h).squeeze(-1)
        if self.priorWeight is not None and prior is not None:
            scores = scores + self.priorWeight * torch.log(prior.clamp(min=PRIOR_FLOOR))
        return torch.log_softmax(scores, dim=1)
