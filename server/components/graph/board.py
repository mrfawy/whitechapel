from functools import cached_property

import networkx as nx
import numpy as np

from components.graph.board_graph import BoardGraph
from components.graph.board_topology import findAlleyAdjacentSpots, isCrossing
from components.graph.jack_graph import JackGraph
from components.graph.police_graph import PoliceGraph

# the path length between two spots no path joins
UNREACHABLE = 10_000


class Board:
    """The board and the facts derived from it. It never changes: one is loaded
    per process (board_loader.loadBoard) and shared by every game; each derived
    fact is computed on first use, then kept.

    g: the whole board, spots and crossings. gBoard, gPolice, gJack: the board,
    the police's graph (crossings) and Jack's graph (spots).
    """

    def __init__(self, g: nx.Graph, gPolice: nx.Graph, gJack: nx.Graph):
        self.g = g
        self.gBoard = BoardGraph(g)
        self.gPolice = PoliceGraph(gPolice)
        self.gJack = JackGraph(gJack)

    @cached_property
    def normalMovePaths(self) -> dict[str, list[tuple[str, list[frozenset[str]]]]]:
        """Per spot id: each neighbouring spot, with the crossings on every street
        path to it. Shared by Jack's real moves and the belief tracker."""
        jack = self.gJack.graph
        return {s: [(m, self._streetPaths(s, m)) for m in nx.neighbors(jack, s)] for s in jack.nodes}

    def _streetPaths(self, a: str, b: str) -> list[frozenset[str]]:
        """The crossings on each street path from spot a to spot b."""
        g = self.g
        streets = nx.subgraph_view(g, filter_node=lambda v: isCrossing(g, v) or v in (a, b))
        return [frozenset(v for v in p if isCrossing(g, v)) for p in nx.all_simple_paths(streets, a, b)]

    @cached_property
    def spotDistances(self) -> np.ndarray:
        """Spot-to-spot shortest normal-move path lengths by spot idx (UNREACHABLE: no path)."""
        spots = self.gJack.locations
        d = np.full((len(spots), len(spots)), UNREACHABLE, dtype=np.int32)
        for src, lengths in nx.all_pairs_shortest_path_length(self.gJack.graph):
            for dst, length in lengths.items():
                d[spots[src].idx, spots[dst].idx] = length
        return d

    @cached_property
    def longestPath(self) -> int:
        """The longest of the shortest paths between two spots (that a path joins)."""
        d = self.spotDistances
        return int(d[d < UNREACHABLE].max())

    @cached_property
    def spotNeighbours(self) -> list[list[int]]:
        """Per spot idx, the spots next to it, police ignored (a coach leg)."""
        spots = self.gJack.locations
        return [[spots[v].idx for v in nx.neighbors(self.gJack.graph, s)] for s in spots]

    @cached_property
    def alleyDestinations(self) -> list[list[int]]:
        """Per spot idx, where an alley move from it can go."""
        spots = self.gJack.locations
        return [[spots[v].idx for v in findAlleyAdjacentSpots(self.g, s)] for s in spots]

    @cached_property
    def crossingSpots(self) -> list[list[int]]:
        """Per crossing idx, the idx of the spots next to it."""
        spots = self.gJack.locations
        return [[spots[s].idx for s in self.gBoard.adjSpotsIds(c)] for c in self.gPolice.getAllLocations()]

    @cached_property
    def crossingDistances(self) -> np.ndarray:
        """Crossing-to-spot path lengths by idx: from the nearest spot next to the
        crossing (an officer there is 0 away from the spots around it). Two crossings
        lie mid-street with no spot next to them; they use the spots next to their
        neighbouring crossings."""
        d, spots = self.spotDistances, self.crossingSpots
        rows = []
        for c in self.gPolice.getAllLocations():
            near = spots[c.idx] or [s for n in self.gPolice.getAdjCross(c) for s in spots[n.idx]]
            rows.append(d[near].min(axis=0))
        return np.stack(rows)
