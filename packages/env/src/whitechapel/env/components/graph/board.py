from functools import cached_property

import networkx as nx
import numpy as np

from whitechapel.env.components.graph.board_topology import findAlleyAdjacentSpots, isCrossing
from whitechapel.env.components.graph.jack_graph import JackGraph
from whitechapel.env.components.graph.police_graph import PoliceGraph


class Board:
    """The board and the facts derived from it. It never changes: one is loaded
    per process (board_loader.loadBoard) and shared by every game; each derived
    fact is computed on first use, then kept.

    It is the one source of the board's facts, by spot and crossing idx: the
    rules and clients ask GraphFacade, which answers from it by location, and
    index-level code (the belief tracker, the RL encoding, shaping and policies)
    reads it directly.

    g: the whole board, spots and crossings. gPolice, gJack: the police's graph
    (crossings) and Jack's graph (spots).
    """

    def __init__(self, g: nx.Graph, gPolice: nx.Graph, gJack: nx.Graph):
        self.g = g
        self.gPolice = PoliceGraph(gPolice)
        self.gJack = JackGraph(gJack)

    @cached_property
    def normalMovePaths(self) -> list[list[tuple[int, list[frozenset[str]]]]]:
        """Per spot idx: each neighbouring spot's idx, with the crossings (ids) on
        every street path to it."""
        spots = self.gJack.locations
        return [[(spots[m].idx, self._streetPaths(s, m)) for m in nx.neighbors(self.gJack.graph, s)] for s in spots]

    def _streetPaths(self, a: str, b: str) -> list[frozenset[str]]:
        """The crossings on each street path from spot a to spot b."""
        g = self.g
        streets = nx.subgraph_view(g, filter_node=lambda v: isCrossing(g, v) or v in (a, b))
        return [frozenset(v for v in p if isCrossing(g, v)) for p in nx.all_simple_paths(streets, a, b)]

    @cached_property
    def spotDistances(self) -> np.ndarray:
        """Spot-to-spot shortest normal-move path lengths by spot idx. Every pair
        has one: the loader refuses a board whose spots aren't all joined."""
        spots = self.gJack.locations
        d = np.zeros((len(spots), len(spots)), dtype=np.int32)
        for src, lengths in nx.all_pairs_shortest_path_length(self.gJack.graph):
            for dst, length in lengths.items():
                d[spots[src].idx, spots[dst].idx] = length
        return d

    @cached_property
    def longestPath(self) -> int:
        """The longest of the shortest paths between two spots."""
        return int(self.spotDistances.max())

    @cached_property
    def spotNeighbours(self) -> list[list[int]]:
        """Per spot idx, the spots next to it, police ignored (a coach leg)."""
        spots = self.gJack.locations
        return [[spots[v].idx for v in nx.neighbors(self.gJack.graph, s)] for s in spots]

    # ---------- Jack's moves, by spot idx: one rule for the game and the belief tracker ----------

    def normalMoves(self, u: int, police: frozenset[str]) -> list[int]:
        """Where a normal move from spot u goes (rulebook p. 15): to a neighbouring
        spot that some street reaches without passing a crossing held by police
        (police: the ids of the crossings they hold)."""
        return [v for v, paths in self.normalMovePaths[u] if any(not (p & police) for p in paths)]

    def coachFirstLegs(self, u: int) -> list[int]:
        """Where a coach's first leg from spot u goes (rulebook p. 19): a neighbouring
        spot, police ignored, from which a second leg can go on without coming back to u."""
        near = self.spotNeighbours
        return [v for v in near[u] if any(w != u for w in near[v])]

    def coachSecondLegs(self, u: int, start: int) -> list[int]:
        """Where a coach's second leg from spot u goes: a neighbouring spot, police
        ignored, other than where the coach started."""
        return [v for v in self.spotNeighbours[u] if v != start]

    @cached_property
    def alleyDestinations(self) -> list[list[int]]:
        """Per spot idx, where an alley move from it can go."""
        spots = self.gJack.locations
        return [[spots[v].idx for v in findAlleyAdjacentSpots(self.g, s)] for s in spots]

    @cached_property
    def crossingSpots(self) -> list[list[int]]:
        """Per crossing idx, the idx of the spots next to it."""
        spots = self.gJack.locations
        return [
            [spots[s].idx for s in nx.neighbors(self.g, c.id) if not isCrossing(self.g, s)]
            for c in self.gPolice.getAllLocations()
        ]

    @cached_property
    def crossingDistances(self) -> np.ndarray:
        """Crossing-to-spot path lengths by idx: from the nearest spot next to the
        crossing (an officer there is 0 away from the spots around it). Two crossings
        lie mid-street with no spot next to them; they use the spots next to their
        neighbouring crossings."""
        d, spots = self.spotDistances, self.crossingSpots
        rows = []
        for c in self.gPolice.getAllLocations():
            near = spots[c.idx] or [s for n in self.gPolice.neighbouringCrossings(c) for s in spots[n.idx]]
            rows.append(d[near].min(axis=0))
        return np.stack(rows)
