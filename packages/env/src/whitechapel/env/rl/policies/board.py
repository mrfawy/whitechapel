"""Board facts shared by the scripted policies (the board never changes)."""

import numpy as np

from whitechapel.env.rl.policies.game_view import GameView


def distances(env: GameView) -> np.ndarray:
    """Spot-to-spot shortest normal-move path lengths, by spot idx."""
    return env.game.graphFacade.board.spotDistances


def crossingSpots(env: GameView) -> list[list[int]]:
    """Per crossing idx, the idx of its adjacent spots."""
    return env.game.graphFacade.board.crossingSpots


def officerSpots(env: GameView) -> list[int]:
    """Spots next to any officer (police positions are public)."""
    cs = crossingSpots(env)
    return sorted({s for loc in env.game.trackingFacade.getAllPoliceLocations() for s in cs[loc.idx]})


def movesLeftAfterThis(env: GameView) -> int:
    """Jack's moves left once the move he's choosing now is made."""
    return env.game.trackingFacade.movesLeft() - 1
