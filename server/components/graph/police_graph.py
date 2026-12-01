from functools import cached_property

import networkx as nx

from components.graph.police_location import PoliceLocation


class PoliceGraph:
    def __init__(self, gPolice: nx.Graph):
        super().__init__()
        self.gPolice = gPolice
        self.idx_id = dict(enumerate(gPolice.nodes))
        self.id_idx = {n: i for i, n in self.idx_id.items()}

    @cached_property
    def locations(self) -> dict[str, PoliceLocation]:
        """Every crossing, by id, in idx order."""
        nodes = self.gPolice.nodes
        return {
            n: PoliceLocation(
                id=n,
                idx=i,
                x=float(nodes[n]["x"]),
                y=float(nodes[n]["y"]),
                marked=bool(nodes[n]["marked"]),
            )
            for i, n in self.idx_id.items()
        }

    @cached_property
    def yellowMarkedSpots(self) -> list[PoliceLocation]:
        return [loc for loc in self.locations.values() if loc.marked]

    def populatePoliceLoc(self, id: str) -> PoliceLocation:
        if id not in self.locations:
            raise ValueError(f"invalid id:{id}")
        return self.locations[id]

    def getAllLocations(self) -> list[PoliceLocation]:
        return list(self.locations.values())

    def getAdjCross(self, loc: PoliceLocation) -> list[PoliceLocation]:
        ids = list(nx.neighbors(self.gPolice, loc.id))
        return [self.populatePoliceLoc(id) for id in ids]
