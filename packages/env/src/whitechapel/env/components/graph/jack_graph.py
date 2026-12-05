from functools import cached_property

import networkx as nx

from whitechapel.env.components.graph.jack_location import JackLocation


class JackGraph:
    """Jack's graph: the spots, joined where a normal move goes (police ignored)."""

    def __init__(self, graph: nx.Graph):
        self.graph = graph

    @cached_property
    def locations(self) -> dict[str, JackLocation]:
        """Every spot, by id, in idx order."""
        nodes = self.graph.nodes
        return {
            n: JackLocation(
                id=n,
                idx=i,
                label=nodes[n]["label"],
                x=float(nodes[n]["x"]),
                y=float(nodes[n]["y"]),
                marked=bool(nodes[n]["marked"]),
            )
            for i, n in enumerate(nodes)
        }

    @cached_property
    def redSpots(self) -> list[JackLocation]:
        return [loc for loc in self.locations.values() if loc.marked]

    def getPossibleHideouts(self) -> list[JackLocation]:
        # any unmarked spot
        return [loc for loc in self.locations.values() if not loc.marked]

    def getAllLocations(self) -> list[JackLocation]:
        return list(self.locations.values())

    def spot(self, id: str) -> JackLocation:
        if id not in self.locations:
            raise ValueError(f"invalid id:{id}")
        return self.locations[id]

    def getAdj(self, src: JackLocation) -> list[JackLocation]:
        return [self.spot(n) for n in nx.neighbors(self.graph, src.id)]

    def dist(self, src: JackLocation, dst: JackLocation) -> int:
        return int(nx.shortest_path_length(self.graph, src.id, dst.id))
