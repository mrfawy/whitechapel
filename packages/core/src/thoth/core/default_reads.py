from thoth.core.game import Game
from thoth.core.represented_side import RepresentedSide


def defaultReads(game: Game) -> frozenset[str]:
    """What the game's own representations of every side read: the optional
    parts its environment runs for any of its own players to be asked about a
    position (a replay's, a recording's)."""
    return frozenset[str]().union(*(RepresentedSide(side).reads for side in game.sides))
