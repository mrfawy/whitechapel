from enum import Enum

from whitechapel.agents.networks.gnn.aggregation import Aggregation


class NetworkKind(str, Enum):
    """The kinds of network a player can have. The value is what a checkpoint
    records as its "net" and what `--net` takes."""

    mlp = "mlp"  # flat: the observation as one vector (doc/rl-review.md B6)
    gnn = "gnn"  # graph network, each node averaging its neighbours (R3)
    gat = "gat"  # graph network with GATv2 attention over the neighbours (R3)

    @property
    def isGraph(self) -> bool:
        """Graph networks have message-passing layers; the flat one has none."""
        return self != NetworkKind.mlp

    @property
    def aggregation(self) -> Aggregation:
        """How a graph network's nodes combine their neighbours' messages."""
        if self == NetworkKind.gnn:
            return Aggregation.mean
        if self == NetworkKind.gat:
            return Aggregation.attention
        raise ValueError(f"{self.value} is not a graph network")
