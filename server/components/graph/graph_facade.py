import networkx as nx

from components.graph.board_loader import loadBoard
from components.graph.board_topology import findAlleyAdjacentSpots
from components.graph.jack_location import JackLocation
from components.graph.police_location import PoliceLocation


class GraphFacade:
    """The board, as the game asks about it: spots and crossings, what is next to
    what, and the moves the streets allow."""

    def __init__(self):
        super().__init__()
        # the board never changes: one per process, shared by every game (doc/rl-review.md P1)
        self.board = loadBoard()

    # ---------- the graphs themselves (the web client draws and searches them) ----------

    def boardGraph(self) -> nx.Graph:
        """The whole board: spots and crossings."""
        return self.board.gBoard.graph

    def jackGraph(self) -> nx.Graph:
        """The spots, joined where a normal move goes (police ignored)."""
        return self.board.gJack.graph

    def policeGraph(self) -> nx.Graph:
        """The crossings, joined where one police move goes."""
        return self.board.gPolice.graph

    # ---------- spots and crossings ----------

    def spot(self, id: str) -> JackLocation:
        """The spot with this id."""
        return self.board.gJack.spot(id)

    def crossing(self, id: str) -> PoliceLocation:
        """The crossing with this id."""
        return self.board.gPolice.crossing(id)

    def getAllSpots(self) -> list[JackLocation]:
        """Every spot, in idx order."""
        return self.board.gJack.getAllLocations()

    def getAllCrossings(self) -> list[PoliceLocation]:
        """Every crossing, in idx order."""
        return self.board.gPolice.getAllLocations()

    def getRedSpots(self) -> list[JackLocation]:
        """The spots marked red: where the murders happen."""
        return self.board.gJack.redSpots

    def getYellowCrossings(self) -> list[PoliceLocation]:
        """The crossings marked yellow: where the officers start."""
        return self.board.gPolice.yellowCrossings

    def getPossibleHideouts(self) -> list[JackLocation]:
        return self.board.gJack.getPossibleHideouts()

    # ---------- what is next to what ----------

    def getAdjCross(self, loc: PoliceLocation) -> list[PoliceLocation]:
        return self.board.gPolice.getAdjCross(loc)

    def adjSpots(self, cross: PoliceLocation) -> list[JackLocation]:
        """The spots next to a crossing."""
        return [self.spot(n) for n in self.board.gBoard.adjSpotsIds(cross)]

    def getAdjSpots(self, loc: JackLocation) -> list[JackLocation]:
        """Spots one dotted-line step away, ignoring police (coach legs)."""
        return self.board.gJack.getAdj(loc)

    def getAlleyDestinations(self, loc: JackLocation) -> list[JackLocation]:
        """Other circles on the perimeter of any block of houses `loc` is on."""
        return [self.spot(n) for n in findAlleyAdjacentSpots(self.board.g, loc.id)]

    # ---------- moves ----------

    def getPossibleNormalMoves(
        self, jackLoc: JackLocation, policeLocations: list[PoliceLocation]
    ) -> list[JackLocation]:
        if not jackLoc:
            return []
        police = {loc.id for loc in policeLocations}
        return [
            self.spot(m)
            for m, paths in self.normalMovePaths(jackLoc.id)
            # jack can't cross police: legal if some connecting street avoids them
            if any(not (p & police) for p in paths)
        ]

    def normalMovePaths(self, spotId: str) -> list[tuple[str, list[frozenset[str]]]]:
        """Each neighbouring spot, with the crossings on every street path to it."""
        return self.board.normalMovePaths[spotId]

    def dist(self, src: JackLocation, dst: JackLocation) -> int:
        return self.board.gJack.dist(src, dst)
