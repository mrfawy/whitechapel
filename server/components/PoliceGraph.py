import logging
from typing import List, Optional
import networkx as nx
from pydantic import BaseModel


class PoliceLocation(BaseModel):
    id: str
    label: Optional[str]
    x: Optional[float]
    y: Optional[float]
    marked: Optional[bool]

    def __hash__(self):
        return hash(self.id)


class PoliceGraph:
    def __init__(self, gPolice: nx.Graph):
        super(PoliceGraph, self).__init__()
        self.gPolice = gPolice

        logging.debug(self.gPolice.nodes)
        self.yellowMarkedSpots = None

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
        if id not in self.gPolice.nodes:
            raise ValueError(f"invalid id:{id}")
        n = self.gPolice.nodes[id]
        return PoliceLocation(
            id=id,
            label=n["label"],
            x=float(n["x"]),
            y=float(n["y"]),
            marked=bool(n["marked"]),
        )
