from thoth.agents.networks.gnn.aggregation import Aggregation
from thoth.agents.networks.gnn.graph_family import GraphFamily
from thoth.agents.networks.network_registry import NETWORKS


@NETWORKS.register("gat")
class GatFamily(GraphFamily):
    """Graph networks whose nodes attend to their neighbours (GATv2, AttentionLayer)."""

    aggregation = Aggregation.attention
