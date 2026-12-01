from enum import Enum


class GameStatusReason(Enum):
    """Why the game ended."""

    JackHasNoValidMoves = 0
    JackArrested = 1
    JackArrivedHideout = 2
