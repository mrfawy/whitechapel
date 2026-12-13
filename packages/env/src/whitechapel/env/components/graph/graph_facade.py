import networkx as nx

from whitechapel.env.components.graph.board_loader import loadBoard
from whitechapel.env.components.graph.jack_location import JackLocation
from whitechapel.env.components.graph.police_location import PoliceLocation


class GraphFacade:
    """The board, as the game and its clients ask about it, by location: spots and
    crossings, what is next to what, and the moves the streets allow. Every fact
    comes from the Board (board.py), which index-level code reads directly."""

    def __init__(self):
        super().__init__()
        # the board never changes: one per process, shared by every game (doc/rl-review.md P1)
        self._board = loadBoard()

    # ---------- the graphs themselves (the web client draws and searches them) ----------

    def boardGraph(self) -> nx.Graph:
        """The whole board: spots and crossings."""
        return self._board.g

    def jackGraph(self) -> nx.Graph:
        """The spots, joined where a normal move goes (police ignored)."""
        return self._board.gJack.graph

    def policeGraph(self) -> nx.Graph:
        """The crossings, joined where one police move goes."""
        return self._board.gPolice.graph

    # ---------- spots and crossings ----------

    def spot(self, id: str) -> JackLocation:
        """The spot with this id."""
        return self._board.gJack.spot(id)

    def crossing(self, id: str) -> PoliceLocation:
        """The crossing with this id."""
        return self._board.gPolice.crossing(id)

    def getAllSpots(self) -> list[JackLocation]:
        """Every spot, in idx order."""
        return self._board.gJack.getAllLocations()

    def getAllCrossings(self) -> list[PoliceLocation]:
        """Every crossing, in idx order."""
        return self._board.gPolice.getAllLocations()

    def getRedSpots(self) -> list[JackLocation]:
        """The spots marked red: where the murders happen."""
        return self._board.gJack.redSpots

    def getYellowCrossings(self) -> list[PoliceLocation]:
        """The crossings marked yellow: where the officers start."""
        return self._board.gPolice.yellowCrossings

    def getPossibleHideouts(self) -> list[JackLocation]:
        return self._board.gJack.getPossibleHideouts()

    # ---------- what is next to what ----------

    def getAdjCross(self, loc: PoliceLocation) -> list[PoliceLocation]:
        return self._board.gPolice.getAdjCross(loc)

    def adjSpots(self, cross: PoliceLocation) -> list[JackLocation]:
        """The spots next to a crossing (Board.crossingSpots)."""
        return self._spots(self._board.crossingSpots[cross.idx])

    def getAdjSpots(self, loc: JackLocation) -> list[JackLocation]:
        """Spots one dotted-line step away, ignoring police (coach legs; Board.spotNeighbours)."""
        return self._spots(self._board.spotNeighbours[loc.idx])

    def getAlleyDestinations(self, loc: JackLocation) -> list[JackLocation]:
        """Other circles on the perimeter of any block of houses `loc` is on (Board.alleyDestinations)."""
        return self._spots(self._board.alleyDestinations[loc.idx])

    # ---------- moves ----------

    def getPossibleNormalMoves(
        self, jackLoc: JackLocation | None, policeLocations: list[PoliceLocation]
    ) -> list[JackLocation]:
        """Jack's normal moves: not through a crossing held by police (Board.normalMoves)."""
        if not jackLoc:
            return []
        police = frozenset(loc.id for loc in policeLocations)
        return self._spots(self._board.normalMoves(jackLoc.idx, police))

    def coachFirstLegs(self, loc: JackLocation) -> list[JackLocation]:
        """Where a coach's first leg goes (Board.coachFirstLegs)."""
        return self._spots(self._board.coachFirstLegs(loc.idx))

    def coachSecondLegs(self, loc: JackLocation, start: JackLocation) -> list[JackLocation]:
        """Where a coach's second leg goes (Board.coachSecondLegs)."""
        return self._spots(self._board.coachSecondLegs(loc.idx, start.idx))

    def getPossiblePoliceMoves(self, at: PoliceLocation, policeLocations: list[PoliceLocation]) -> list[PoliceLocation]:
        """An officer's moves (rulebook p. 16): up to two crossings along the
        streets, onto a crossing no other officer holds. Staying put is one of them:
        the police graph joins every crossing to itself (board_loader, G1)."""
        others = [loc for loc in policeLocations if loc != at]
        return [c for c in self.getAdjCross(at) if c not in others]

    def _spots(self, idxs: list[int]) -> list[JackLocation]:
        spots = self.getAllSpots()
        return [spots[i] for i in idxs]

    def spotDistance(self, src: JackLocation, dst: JackLocation) -> int:
        """The fewest normal moves between two spots, police ignored (Board.spotDistances)."""
        return int(self._board.spotDistances[src.idx, dst.idx])
