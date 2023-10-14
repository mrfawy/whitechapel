from typing import List, Optional
from pydantic import BaseModel
import networkx as nx
from components.graph.BoardLocation import BoardLocation
from components.graph.JackGraph import JackLocation
from components.graph.PoliceGraph import PoliceLocation


class BoardGraph:
    def __init__(self, gBoard: nx.Graph):
        super(BoardGraph, self).__init__()
        self.gBoard = gBoard
        self.id_idx = {}
        self.idx_id = {}
        for i, n in enumerate(gBoard.nodes):
            self.idx_id[i] = n
            self.id_idx[n] = i

    def getAllLocations(self) -> List[BoardLocation]:
        return [self.populateBoardLoc(n) for n in self.gBoard.nodes]

    def populateBoardLoc(self, id: str):
        if id not in self.gBoard.nodes:
            raise ValueError(f"invalid id:{id}")
        n = self.gBoard.nodes[id]
        return BoardLocation(
            id=id,
            idx=self.id_idx[id],
            x=float(n["x"]),
            y=float(n["y"]),
        )

    def adjSpots(self, cross: PoliceLocation) -> List[JackLocation]:
        raise Exception("not implemented")
