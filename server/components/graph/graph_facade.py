import networkx as nx

import graph_loader
import graph_traversal
from components.graph.board_graph import BoardGraph
from components.graph.jack_graph import JackGraph
from components.graph.jack_location import JackLocation
from components.graph.police_graph import PoliceGraph
from components.graph.police_location import PoliceLocation

# The board never changes at runtime, so it's loaded once per process and shared
# by every GraphFacade (doc/rl-review.md P1).
_BOARD = None
# spot id -> [(neighbour spot id, [crossing-id set of each connecting street path])]
_MOVE_PATHS: dict[str, list[tuple[str, list[frozenset[str]]]]] = {}


class GraphFacade:
    def __init__(self):
        super().__init__()
        global _BOARD
        if _BOARD is None:
            g = graph_loader.loadGraph()
            _BOARD = (
                g,
                BoardGraph(g),
                PoliceGraph(graph_loader.calcPoliceGraph(g)),
                JackGraph(graph_loader.calcJackGraph(g)),
            )
        self.g, self.gBoard, self.gPolice, self.gJack = _BOARD

    def getAllSpots(self) -> list[JackLocation]:
        return self.gJack.getAllLocations()

    def getAllCrossings(self) -> list[PoliceLocation]:
        return self.gPolice.getAllLocations()

    def getAdjCross(self, loc: PoliceLocation) -> list[PoliceLocation]:
        return self.gPolice.getAdjCross(loc)

    def adjSpots(self, cross: PoliceLocation) -> list[JackLocation]:
        return [self.populateSpot(n) for n in self.gBoard.adjSpotsIds(cross)]

    def getAdjSpots(self, loc: JackLocation) -> list[JackLocation]:
        """Spots one dotted-line step away, ignoring police (coach legs)."""
        return self.gJack.getAdj(loc)

    def getAlleyDestinations(self, loc: JackLocation) -> list[JackLocation]:
        """Other circles on the perimeter of any block of houses `loc` is on."""
        return [self.populateSpot(n) for n in graph_traversal.findAlleyAdjacentSpots(self.g, loc.id)]

    def getPossibleHideouts(self) -> list[JackLocation]:
        return self.gJack.getPossibleHideouts()

    def populateSpot(self, id) -> JackLocation:
        return self.gJack.populateJackLoc(id)

    def populateCrossing(self, id) -> PoliceLocation:
        return self.gPolice.populatePoliceLoc(id)

    def getMarkedSpots_red(self) -> list[JackLocation]:
        return self.gJack.getRedMarkedSpots()

    def getMarkedSpots_yellow(self) -> list[PoliceLocation]:
        return self.gPolice.getYellowMarkedSpots()

    def getPossibleNormalMoves(
        self, jackLoc: JackLocation, policeLocations: list[PoliceLocation]
    ) -> list[JackLocation]:
        if not jackLoc:
            return []
        police = {loc.id for loc in policeLocations}
        return [
            self.gJack.populateJackLoc(m)
            for m, paths in self.normalMovePaths(jackLoc.id)
            # jack can't cross police: legal if some connecting street avoids them
            if any(not (p & police) for p in paths)
        ]

    def normalMovePaths(self, spotId: str) -> list[tuple[str, list[frozenset[str]]]]:
        """Each neighbouring spot, with the crossings on every street path to it.

        Computed once per spot and cached; shared by Jack's real moves and the
        belief tracker.
        """
        if spotId not in _MOVE_PATHS:
            gBoard = self.gBoard.gBoard
            out = []
            for m in nx.neighbors(self.gJack.gJack, spotId):
                sub = graph_traversal.subGraphSpotView(gBoard, [spotId, m])
                paths = [
                    frozenset(v for v in p if graph_traversal.isCrossing(gBoard, v))
                    for p in graph_traversal.allPaths(sub, spotId, m)
                ]
                out.append((m, paths))
            _MOVE_PATHS[spotId] = out
        return _MOVE_PATHS[spotId]

    def dist(self, src: JackLocation, dst: JackLocation) -> int:
        return self.gJack.dist(src, dst)

    # get min dist to nearest adj spot
    def distToAgent(self, src: JackLocation, cross: PoliceLocation) -> int:
        adj = self.adjSpots(cross)
        res = 1e3
        for spot in adj:
            res = min(res, self.dist(src, spot))
        return int(res)

    def getMaxDist(self):
        d = 0
        for i in self.getAllSpots():
            for j in self.getAllSpots():
                d = max(d, self.dist(i, j))
        return d
