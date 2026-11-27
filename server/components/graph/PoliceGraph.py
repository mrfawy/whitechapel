import logging
from typing import List, Optional
import networkx as nx
from pydantic import BaseModel

from components.graph.BoardLocation import BoardLocation


class PoliceLocation(BoardLocation):
    marked: Optional[bool]

    def __hash__(self):
        return hash(self.id)


class PoliceGraph:
    def __init__(self, gPolice: nx.Graph):
        super(PoliceGraph, self).__init__()
        self.gPolice = gPolice

        logging.debug(self.gPolice.nodes)
        self.yellowMarkedSpots = None
        self._locCache = {}

        self.id_idx = {}
        self.idx_id = {}
        for i, n in enumerate(gPolice.nodes):
            self.idx_id[i] = n
            self.id_idx[n] = i

    def getYellowMarkedSpots(self) -> List[PoliceLocation]:
        if not self.yellowMarkedSpots:
            self.yellowMarkedSpots = [
                self.populatePoliceLoc(n)
                for n in self.gPolice.nodes
                if bool(self.gPolice.nodes[n]["marked"])
            ]
            logging.debug(f"yellow:{self.yellowMarkedSpots}")
        return self.yellowMarkedSpots

    def populatePoliceLoc(self, id: str):
        if id in self._locCache:
            return self._locCache[id]
        if id not in self.gPolice.nodes:
            raise ValueError(f"invalid id:{id}")
        n = self.gPolice.nodes[id]
        self._locCache[id] = PoliceLocation(
            id=id,
            idx=self.id_idx[id],
            x=float(n["x"]),
            y=float(n["y"]),
            marked=bool(n["marked"]),
        )
        return self._locCache[id]

    def getAllLocations(self) -> List[PoliceLocation]:
        return [self.populatePoliceLoc(n) for n in self.gPolice.nodes]

    def getAdjCross(self, loc: PoliceLocation) -> List[PoliceLocation]:
        ids = [n for n in nx.neighbors(self.gPolice, loc.id)]
        return [self.populatePoliceLoc(id) for id in ids]
