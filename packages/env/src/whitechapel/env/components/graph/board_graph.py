import networkx as nx

from whitechapel.env.components.graph.node_type import NodeType
from whitechapel.env.components.graph.police_location import PoliceLocation


class BoardGraph:
    """The whole board: spots and crossings, joined by the streets."""

    def __init__(self, graph: nx.Graph):
        self.graph = graph

    def isJackLocation(self, id):
        return self.graph.nodes[id]["type"] == NodeType.spot

    def adjSpotsIds(self, cross: PoliceLocation) -> list[str]:
        return [n for n in nx.neighbors(self.graph, cross.id) if self.isJackLocation(n)]
