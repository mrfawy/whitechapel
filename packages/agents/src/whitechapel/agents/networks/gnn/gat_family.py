from whitechapel.agents.networks.gnn.aggregation import Aggregation
from whitechapel.agents.networks.gnn.graph_family import GraphFamily
from whitechapel.agents.networks.network_registry import registerNetwork


@registerNetwork("gat")
class GatFamily(GraphFamily):
    """Graph networks whose nodes attend to their neighbours (GATv2, AttentionLayer)."""

    aggregation = Aggregation.attention
