"""Jack's moves among the legal commands, for the tests that play him."""

from whitechapel.env.commands.command import Command
from whitechapel.env.commands.jack_commands import DeclareEscape, JackMove
from whitechapel.env.components.graph.graph_facade import GraphFacade
from whitechapel.env.components.graph.jack_location import JackLocation
from whitechapel.env.testing.spots import spotDistance


def jackMoves(commands: list[Command]) -> list[JackMove]:
    """The commands that move Jack (normal, alley, coach), in their order."""
    return [c for c in commands if isinstance(c, JackMove)]


def headHome(graphFacade: GraphFacade, commands: list[Command], hideout: JackLocation | None) -> Command:
    """Jack declares when he can; otherwise the move that ends closest to his hideout."""
    declare = [c for c in commands if isinstance(c, DeclareEscape)]
    if declare:
        return declare[0]
    assert hideout is not None
    return min(jackMoves(commands), key=lambda c: spotDistance(c.to, hideout))
