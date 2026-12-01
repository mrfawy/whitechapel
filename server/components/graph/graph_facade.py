from components.graph.board_loader import loadBoard
from components.graph.board_topology import findAlleyAdjacentSpots
from components.graph.jack_location import JackLocation
from components.graph.police_location import PoliceLocation


class GraphFacade:
    def __init__(self):
        super().__init__()
        # the board never changes: one per process, shared by every game (doc/rl-review.md P1)
        self.board = loadBoard()
        self.g = self.board.g
        self.gBoard = self.board.gBoard
        self.gPolice = self.board.gPolice
        self.gJack = self.board.gJack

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
        return [self.populateSpot(n) for n in findAlleyAdjacentSpots(self.g, loc.id)]

    def getPossibleHideouts(self) -> list[JackLocation]:
        return self.gJack.getPossibleHideouts()

    def populateSpot(self, id) -> JackLocation:
        return self.gJack.populateJackLoc(id)

    def populateCrossing(self, id) -> PoliceLocation:
        return self.gPolice.populatePoliceLoc(id)

    def getMarkedSpots_red(self) -> list[JackLocation]:
        return self.gJack.redMarkedSpots

    def getMarkedSpots_yellow(self) -> list[PoliceLocation]:
        return self.gPolice.yellowMarkedSpots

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
        """Each neighbouring spot, with the crossings on every street path to it."""
        return self.board.normalMovePaths[spotId]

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
