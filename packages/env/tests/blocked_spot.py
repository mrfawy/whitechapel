"""A spot five officers can cut Jack off at, for the rule tests that need Jack
with no normal move (rulebook p. 15): a real position, not a faked board."""

from whitechapel.env.components.graph.graph_facade import GraphFacade
from whitechapel.env.components.graph.jack_location import JackLocation
from whitechapel.env.components.graph.police_location import PoliceLocation


def blockedSpot(gf: GraphFacade) -> tuple[JackLocation, list[PoliceLocation]]:
    """The first spot with at most five crossings next to it, and those crossings:
    officers on them leave Jack there no normal move."""
    for spot in gf.getAllSpots():
        around = [c for c in gf.getAllCrossings() if spot in gf.adjSpots(c)]
        if len(around) <= 5:
            return spot, around
    raise ValueError("no spot on the board that five officers can cut off")
