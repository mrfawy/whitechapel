from whitechapel.agents.networks.gnn.aggregation import Aggregation
from whitechapel.agents.networks.gnn.graph_family import GraphFamily
from whitechapel.agents.networks.network_registry import registerNetwork


@registerNetwork("gnn")
class GnnFamily(GraphFamily):
    """Graph networks whose nodes average their neighbours (MessageLayer)."""

    aggregation = Aggregation.mean
