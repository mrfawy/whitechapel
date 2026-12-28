"""What the tests set Jack's positions up with: the spots next to one, and how
far apart two are, both with the police ignored."""

from whitechapel.env.components.graph.board_loader import loadBoard
from whitechapel.env.components.graph.graph_facade import GraphFacade
from whitechapel.env.components.graph.jack_location import JackLocation


def neighbouringSpots(spot: JackLocation) -> list[JackLocation]:
    """The spots one dotted-line step from `spot` (Board.spotNeighbours)."""
    spots = GraphFacade().spots()
    return [spots[idx] for idx in loadBoard().spotNeighbours[spot.idx]]


def spotDistance(start: JackLocation, end: JackLocation) -> int:
    """The fewest normal moves from `start` to `end` (Board.spotDistances)."""
    return int(loadBoard().spotDistances[start.idx, end.idx])
