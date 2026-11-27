import logging
from typing import List, Optional
import networkx as nx

from components.graph.BoardLocation import BoardLocation


class JackLocation(BoardLocation):
    label: Optional[str]
    marked: Optional[bool]


class JackGraph:
    def __init__(self, gJack: nx.Graph):
        super(JackGraph, self).__init__()
        self.gJack = gJack
        logging.debug(self.gJack.nodes["n0"])
        self.redMarkedSpots = None
        self._locCache = {}
        self.id_idx = {}
        self.idx_id = {}
        for i, n in enumerate(gJack.nodes):
            self.idx_id[i] = n
            self.id_idx[n] = i

    def getRedMarkedSpots(self) -> List[JackLocation]:
        if not self.redMarkedSpots:
            self.redMarkedSpots = [
                self.populateJackLoc(n)
                for n in self.gJack.nodes
                if bool(self.gJack.nodes[n]["marked"])
            ]
            logging.debug(f"red:{self.redMarkedSpots}")
        return self.redMarkedSpots

    def getPossibleHideouts(self) -> List[JackLocation]:
        # any unmarked spot
        return [
            self.populateJackLoc(n)
            for n in self.gJack.nodes
            if not bool(self.gJack.nodes[n]["marked"])
        ]

    def getAllLocations(self) -> List[JackLocation]:
        return [self.populateJackLoc(n) for n in self.gJack.nodes]

    def populateJackLoc(self, id: str):
        if id in self._locCache:
            return self._locCache[id]
        if id not in self.gJack.nodes:
            raise ValueError(f"invalid id:{id}")
        n = self.gJack.nodes[id]
        self._locCache[id] = JackLocation(
            id=id,
            idx=self.id_idx[id],
            label=n["label"],
            x=float(n["x"]),
            y=float(n["y"]),
            marked=bool(n["marked"]),
        )
        return self._locCache[id]

    def getAdj(self, src: JackLocation) -> List[JackLocation]:
        return [self.populateJackLoc(n) for n in list(nx.neighbors(self.gJack, src.id))]

    def dist(self, src: JackLocation, dst: JackLocation) -> int:
        return nx.algorithms.shortest_path_length(self.gJack, src.id, dst.id)
