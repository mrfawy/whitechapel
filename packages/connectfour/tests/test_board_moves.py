"""A board after a drop, and from the other seat's side (connectfour/board_moves.py)."""

import numpy as np

from connectfour.board_moves import dropped, flipped
from connectfour.column_threats import OTHER, OWN


def test_a_drop_lands_on_the_lowest_empty_row_of_its_column():
    board = np.zeros((6, 7, 2), dtype=np.int8)
    board[5, 2, OTHER] = 1
    after = dropped(board, 2)
    assert after is not None and after[4, 2, OWN] == 1 and after.sum() == 2
    assert board.sum() == 1  # the board it was given is unchanged


def test_a_full_column_takes_no_drop():
    board = np.zeros((6, 7, 2), dtype=np.int8)
    board[:, 0, OWN] = 1
    assert dropped(board, 0) is None


def test_flipped_swaps_whose_pieces_are_whose():
    board = np.zeros((6, 7, 2), dtype=np.int8)
    board[5, 0, OWN] = 1
    assert flipped(board)[5, 0, OTHER] == 1 and flipped(board)[5, 0, OWN] == 0
