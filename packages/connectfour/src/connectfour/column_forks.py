"""Two moves ahead, read from a seat's board alone: whether a drop leaves the
seat two wins at once (a fork: the other can block only one), and whether it
lets the other make one with its reply. What the tactician bot plays by and
the blunders probe judges by."""

import numpy as np

from connectfour.board_moves import dropped, flipped
from connectfour.column_threats import COLUMNS, OWN_WIN, columnThreats

FORK = 2  # immediate wins at once: the other can block only one


def wins(board: np.ndarray) -> int:
    """How many columns win at once for the board's seat."""
    return int(columnThreats(board)[OWN_WIN].sum())


def forks(board: np.ndarray, column: int) -> bool:
    """Whether the seat's drop in `column` leaves it two wins at once."""
    after = dropped(board, column)
    return after is not None and wins(after) >= FORK


def allowsAFork(board: np.ndarray, column: int) -> bool:
    """Whether, after the seat's drop in `column`, the other has a drop that forks."""
    after = dropped(board, column)
    if after is None:
        return False
    other = flipped(after)
    return any(forks(other, reply) for reply in range(COLUMNS))
