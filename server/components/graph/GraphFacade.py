from typing import List
import networkx as nx
import GraphLoader as gl
from components.graph.BoardGraph import BoardGraph
from components.graph.JackGraph import JackGraph, JackLocation
from components.graph.PoliceGraph import PoliceGraph, PoliceLocation

import GraphTraversal as gt


class GraphFacade:
    def __init__(self, graph: nx.Graph = None):
        super(GraphFacade, self).__init__()
        if not graph:
            self.g = gl.loadGraph()
        self.gBoard = BoardGraph(self.g)
        self.gPolice = PoliceGraph(gl.calcPoliceGraph(self.g))
        self.gJack = JackGraph(gl.calcJackGraph(self.g))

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
        res = list()
        if jackLoc:
            node = jackLoc.id
            gJack: nx.Graph = self.gJack.gJack
            gBoard: nx.Graph = self.gBoard.gBoard
            for m in list(nx.neighbors(gJack, node)):
                # jack can't cross police
                subsetBoard = gt.subGraphSpotView(gBoard, [node, m])

                canCross = False
                for p in gt.allPaths(subsetBoard, node, m):
                    intermediateCrossings = set(
                        [v for v in p if gt.isCrossing(gBoard, v)]
                    )

                    if not intermediateCrossings.intersection(
                        [l.id for l in policeLocations]
                    ):
                        canCross = True

                if canCross:
                    res.append(m)

        out = [self.gJack.populateJackLoc(n) for n in res]

        return out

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
