"""Board facts shared by the scripted policies (the board never changes)."""

import numpy as np

from rl.env import WhitechapelEnv


def distances(env: WhitechapelEnv) -> np.ndarray:
    """Spot-to-spot shortest normal-move path lengths, by spot idx."""
    return env.game.graphFacade.board.spotDistances


def crossingSpots(env: WhitechapelEnv) -> list[list[int]]:
    """Per crossing idx, the idx of its adjacent spots."""
    return env.game.graphFacade.board.crossingSpots


def officerSpots(env: WhitechapelEnv) -> list[int]:
    """Spots next to any officer (police positions are public)."""
    cs = crossingSpots(env)
    return sorted({s for loc in env.game.trackingFacade.getAllPoliceLocations() for s in cs[loc.idx]})


def movesLeftAfterThis(env: WhitechapelEnv) -> int:
    """Jack's moves left once the move he's choosing now is made."""
    mt = env.game.trackingFacade.moveTracker
    return mt.maxMoves - mt.currentMove - 1
