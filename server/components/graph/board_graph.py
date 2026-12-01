import networkx as nx

from components.graph.node_type import NodeType
from components.graph.police_location import PoliceLocation


class BoardGraph:
    def __init__(self, gBoard: nx.Graph):
        super().__init__()
        self.gBoard = gBoard
        self.id_idx = {}
        self.idx_id = {}
        for i, n in enumerate(gBoard.nodes):
            self.idx_id[i] = n
            self.id_idx[n] = i

    def isJackLocation(self, id):
        return self.gBoard.nodes[id]["type"] == NodeType.spot

    def adjSpotsIds(self, cross: PoliceLocation) -> list[str]:
        return [n for n in nx.neighbors(self.gBoard, cross.id) if self.isJackLocation(n)]
