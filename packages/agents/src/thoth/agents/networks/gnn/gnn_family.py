from thoth.agents.networks.gnn.aggregation import Aggregation
from thoth.agents.networks.gnn.graph_family import GraphFamily
from thoth.agents.networks.network_registry import NETWORKS


@NETWORKS.register("gnn")
class GnnFamily(GraphFamily):
    """Graph networks whose nodes average their neighbours (MessageLayer)."""

    aggregation = Aggregation.mean
