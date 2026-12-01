from functools import cached_property

import networkx as nx

from components.graph.jack_location import JackLocation


class JackGraph:
    def __init__(self, gJack: nx.Graph):
        super().__init__()
        self.gJack = gJack
        self.idx_id = dict(enumerate(gJack.nodes))
        self.id_idx = {n: i for i, n in self.idx_id.items()}

    @cached_property
    def locations(self) -> dict[str, JackLocation]:
        """Every spot, by id, in idx order."""
        nodes = self.gJack.nodes
        return {
            n: JackLocation(
                id=n,
                idx=i,
                label=nodes[n]["label"],
                x=float(nodes[n]["x"]),
                y=float(nodes[n]["y"]),
                marked=bool(nodes[n]["marked"]),
            )
            for i, n in self.idx_id.items()
        }

    @cached_property
    def redMarkedSpots(self) -> list[JackLocation]:
        return [loc for loc in self.locations.values() if loc.marked]

    def getPossibleHideouts(self) -> list[JackLocation]:
        # any unmarked spot
        return [loc for loc in self.locations.values() if not loc.marked]

    def getAllLocations(self) -> list[JackLocation]:
        return list(self.locations.values())

    def populateJackLoc(self, id: str) -> JackLocation:
        if id not in self.locations:
            raise ValueError(f"invalid id:{id}")
        return self.locations[id]

    def getAdj(self, src: JackLocation) -> list[JackLocation]:
        return [self.populateJackLoc(n) for n in list(nx.neighbors(self.gJack, src.id))]

    def dist(self, src: JackLocation, dst: JackLocation) -> int:
        return nx.algorithms.shortest_path_length(self.gJack, src.id, dst.id)
