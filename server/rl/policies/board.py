"""Board facts shared by the scripted policies (the board never changes)."""

from functools import lru_cache

import numpy as np

from components.track.belief import board_cache
from rl.env import WhitechapelEnv


def distances(env: WhitechapelEnv) -> np.ndarray:
    """Spot-to-spot shortest normal-move path lengths, by spot idx."""
    return board_cache.distances(env.game.graphFacade)


@lru_cache(maxsize=1)
def _crossingSpots(gf) -> tuple[list[int], ...]:
    return tuple([s.idx for s in gf.adjSpots(c)] for c in gf.getAllCrossings())


def crossingSpots(env: WhitechapelEnv) -> tuple[list[int], ...]:
    """Per crossing idx, the idx of its adjacent spots."""
    return _crossingSpots(env.game.graphFacade)


def officerSpots(env: WhitechapelEnv) -> list[int]:
    """Spots next to any officer (police positions are public)."""
    cs = crossingSpots(env)
    return sorted({s for loc in env.game.trackingFacade.getAllPoliceLocations() for s in cs[loc.idx]})


def movesLeftAfterThis(env: WhitechapelEnv) -> int:
    """Jack's moves left once the move he's choosing now is made."""
    mt = env.game.trackingFacade.moveTracker
    return mt.maxMoves - mt.currentMove - 1
