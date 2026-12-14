from functools import cached_property

import networkx as nx

from whitechapel.env.components.graph.police_location import PoliceLocation


class PoliceGraph:
    """The police's graph: the crossings, joined where one police move goes."""

    def __init__(self, graph: nx.Graph):
        self.graph = graph

    @cached_property
    def locations(self) -> dict[str, PoliceLocation]:
        """Every crossing, by id, in idx order."""
        nodes = self.graph.nodes
        return {
            n: PoliceLocation(
                id=n,
                idx=i,
                x=float(nodes[n]["x"]),
                y=float(nodes[n]["y"]),
                marked=bool(nodes[n]["marked"]),
            )
            for i, n in enumerate(nodes)
        }

    @cached_property
    def yellowCrossings(self) -> list[PoliceLocation]:
        return [loc for loc in self.locations.values() if loc.marked]

    def crossing(self, id: str) -> PoliceLocation:
        if id not in self.locations:
            raise ValueError(f"invalid id:{id}")
        return self.locations[id]

    def getAllLocations(self) -> list[PoliceLocation]:
        return list(self.locations.values())

    def neighbouringCrossings(self, loc: PoliceLocation) -> list[PoliceLocation]:
        return [self.crossing(id) for id in nx.neighbors(self.graph, loc.id)]
