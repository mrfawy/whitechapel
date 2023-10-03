import logging
from typing import List, Optional
import networkx as nx
from pydantic import BaseModel


class JackLocation(BaseModel):
    id: str
    label: Optional[str]
    x: Optional[float]
    y: Optional[float]
    marked: Optional[bool]

    def __hash__(self):
        return hash(self.id)


class JackGraph:
    def __init__(self, gJack: nx.Graph):
        super(JackGraph, self).__init__()
        self.gJack = gJack
        logging.debug(self.gJack.nodes["n0"])
        self.redMarkedSpots = None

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

    def populateJackLoc(self, id: str):
        if id not in self.gJack.nodes:
            raise ValueError(f"invalid id:{id}")
        n = self.gJack.nodes[id]
        return JackLocation(
            id=id,
            label=n["label"],
            x=float(n["x"]),
            y=float(n["y"]),
            marked=bool(n["marked"]),
        )
