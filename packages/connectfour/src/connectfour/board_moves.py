"""A seat's board after a drop, and from the other seat's side: what a bot
that looks two moves ahead tries on a copy, never on the game itself
(PettingZoo's planes: plane 0 the seat's own pieces, plane 1 the other's)."""

import numpy as np

from connectfour.column_threats import OWN, landingRow


def dropped(board: np.ndarray, column: int, plane: int = OWN) -> np.ndarray | None:
    """The board with a piece of `plane`'s dropped in `column`; None when the column is full."""
    row = landingRow(board, column)
    if row is None:
        return None
    after = board.copy()
    after[row, column, plane] = 1
    return after


def flipped(board: np.ndarray) -> np.ndarray:
    """The same board seen from the other seat: its planes swapped."""
    return board[:, :, ::-1]
