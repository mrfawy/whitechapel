from typing import Dict, FrozenSet, List, Tuple
import networkx as nx
import GraphLoader as gl
from components.graph.BoardGraph import BoardGraph
from components.graph.JackGraph import JackGraph
from components.graph.JackLocation import JackLocation
from components.graph.PoliceGraph import PoliceGraph
from components.graph.PoliceLocation import PoliceLocation

import GraphTraversal as gt


# The board never changes at runtime, so it's loaded once per process and shared
# by every GraphFacade (doc/rl-review.md P1).
_BOARD = None
# spot id -> [(neighbour spot id, [crossing-id set of each connecting street path])]
_MOVE_PATHS: Dict[str, List[Tuple[str, List[FrozenSet[str]]]]] = {}


class GraphFacade:
    def __init__(self):
        super(GraphFacade, self).__init__()
        global _BOARD
        if _BOARD is None:
            g = gl.loadGraph()
            _BOARD = (
                g,
                BoardGraph(g),
                PoliceGraph(gl.calcPoliceGraph(g)),
                JackGraph(gl.calcJackGraph(g)),
            )
        self.g, self.gBoard, self.gPolice, self.gJack = _BOARD

    def getAllSpots(self) -> List[JackLocation]:
        return self.gJack.getAllLocations()

    def getAllCrossings(self) -> List[PoliceLocation]:
        return self.gPolice.getAllLocations()

    def getAdjCross(self, loc: PoliceLocation) -> List[PoliceLocation]:
        return self.gPolice.getAdjCross(loc)

    def adjSpots(self, cross: PoliceLocation) -> List[JackLocation]:
        return [self.populateSpot(n) for n in self.gBoard.adjSpotsIds(cross)]

    def getAdjSpots(self, loc: JackLocation) -> List[JackLocation]:
        """Spots one dotted-line step away, ignoring police (coach legs)."""
        return self.gJack.getAdj(loc)

    def getAlleyDestinations(self, loc: JackLocation) -> List[JackLocation]:
        """Other circles on the perimeter of any block of houses `loc` is on."""
        return [self.populateSpot(n) for n in gt.findAlleyAdjacentSpots(self.g, loc.id)]

    def getPossibleHideouts(self) -> List[JackLocation]:
        return self.gJack.getPossibleHideouts()

    def populateSpot(self, id) -> JackLocation:
        return self.gJack.populateJackLoc(id)

    def populateCrossing(self, id) -> PoliceLocation:
        return self.gPolice.populatePoliceLoc(id)

    def getMarkedSpots_red(self) -> List[JackLocation]:
        return self.gJack.getRedMarkedSpots()

    def getMarkedSpots_yellow(self) -> List[PoliceLocation]:
        return self.gPolice.getYellowMarkedSpots()

    def getPossibleNormalMoves(
        self, jackLoc: JackLocation, policeLocations: List[PoliceLocation]
    ) -> List[JackLocation]:
        if not jackLoc:
            return []
        police = {l.id for l in policeLocations}
        return [
            self.gJack.populateJackLoc(m)
            for m, paths in self.normalMovePaths(jackLoc.id)
            # jack can't cross police: legal if some connecting street avoids them
            if any(not (p & police) for p in paths)
        ]

    def normalMovePaths(self, spotId: str) -> List[Tuple[str, List[FrozenSet[str]]]]:
        """Each neighbouring spot, with the crossings on every street path to it.

        Computed once per spot and cached; shared by Jack's real moves and the
        belief tracker.
        """
        if spotId not in _MOVE_PATHS:
            gBoard = self.gBoard.gBoard
            out = []
            for m in nx.neighbors(self.gJack.gJack, spotId):
                sub = gt.subGraphSpotView(gBoard, [spotId, m])
                paths = [
                    frozenset(v for v in p if gt.isCrossing(gBoard, v))
                    for p in gt.allPaths(sub, spotId, m)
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
        for l in adj:
            res = min(res, self.dist(src, l))
        return int(res)

    def getMaxDist(self):
        d = 0
        for i in self.getAllSpots():
            for j in self.getAllSpots():
                d = max(d, self.dist(i, j))
        return d
