"""Jack's moves among the legal commands, for the tests that play him."""

from whitechapel.env.commands.command import Command
from whitechapel.env.commands.jack_commands import DeclareEscape, MoveJackAlley, MoveJackCoach, MoveJackNormal
from whitechapel.env.components.graph.graph_facade import GraphFacade
from whitechapel.env.components.graph.jack_location import JackLocation

JackMove = MoveJackNormal | MoveJackAlley | MoveJackCoach


def jackMoves(cmds: list[Command]) -> list[JackMove]:
    """The commands that move Jack (normal, alley, coach), in their order."""
    return [c for c in cmds if isinstance(c, JackMove)]


def headHome(gf: GraphFacade, cmds: list[Command], hideout: JackLocation | None) -> Command:
    """Jack declares when he can; otherwise the move that ends closest to his hideout."""
    declare = [c for c in cmds if isinstance(c, DeclareEscape)]
    if declare:
        return declare[0]
    assert hideout is not None
    return min(jackMoves(cmds), key=lambda c: gf.spotDistance(c.to, hideout))
