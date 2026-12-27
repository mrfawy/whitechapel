"""The searcher's negamax (connectfour/negamax.py), from a seat's board."""

import numpy as np

from connectfour.column_threats import OTHER, OWN
from connectfour.negamax import WIN, columnScores, score


def test_a_seat_that_can_win_at_once_scores_a_win():
    board = np.zeros((6, 7, 2), dtype=np.int8)
    board[5, 0:3, OWN] = 1
    assert score(board, 2, -WIN * 2, WIN * 2) > WIN - 1


def test_the_winning_drop_scores_highest():
    board = np.zeros((6, 7, 2), dtype=np.int8)
    board[5, 0:3, OWN] = 1
    board[4, 0:2, OTHER] = 1
    scores = columnScores(board, 1)
    assert max(scores, key=lambda column: scores[column]) == 3


def test_a_drop_that_leaves_the_other_a_win_scores_a_loss():
    board = np.zeros((6, 7, 2), dtype=np.int8)
    board[5, 0:3, OTHER] = 1  # the other threatens (5, 3)
    scores = columnScores(board, 1)
    assert scores[3] > -WIN and all(scores[column] < -WIN + 10 for column in scores if column != 3)
