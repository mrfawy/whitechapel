"""Game facts the scripted policies share; the board's own facts are loadBoard()'s
(env/components/graph/board.py)."""

from whitechapel.env.components.graph.board_loader import loadBoard
from whitechapel.env.rl.policies.game_view import GameView


def officerSpots(env: GameView) -> list[int]:
    """Spots next to any officer (police positions are public)."""
    cs = loadBoard().crossingSpots
    return sorted({s for loc in env.game.trackingFacade.getAllPoliceLocations() for s in cs[loc.idx]})


def movesLeftAfterThis(env: GameView) -> int:
    """Jack's moves left once the move he's choosing now is made."""
    return env.game.trackingFacade.movesLeft() - 1
