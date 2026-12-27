"""The endgame representation (connectfour/endgame_representation.py) and the
threat cells it adds (column_threats.threatCells)."""

import numpy as np

from connectfour.column_threats import OTHER, OWN, threatCells
from connectfour.connect_four_game import ConnectFourGame
from connectfour.connect_four_side import ConnectFourSide
from connectfour.endgame_representation import THREAT_CELLS, EndgameRepresentation

GAME = ConnectFourGame()
RED = ConnectFourSide.red


def test_a_threat_cell_out_of_reach_is_seen():
    board = np.zeros((6, 7, 2), dtype=np.int8)
    board[2, 0:3, OWN] = 1  # the seat's three on row 2, columns 0-2: (2, 3) completes them
    board[3:6, 0:3, OTHER] = 1  # held up by the other's pieces; column 3 empty, so (2, 3) is far off
    cells = threatCells(board)
    assert cells[2, 3, OWN] == 1 and cells[5, 3, OWN] == 0
    assert cells[5, 3, OTHER] == 1  # the other's bottom row of three, beside it


def test_an_occupied_cell_is_never_a_threat_cell():
    board = np.zeros((6, 7, 2), dtype=np.int8)
    board[5, 0:4, OWN] = 1
    assert not threatCells(board)[5, 0:4].any()


def test_the_representation_adds_the_threat_cells_and_fits_its_space():
    env = GAME.env("game", frozenset())
    env.reset(seed=0)
    for move in [0, 6, 1, 6, 2]:
        env.step(move)
    observation = EndgameRepresentation().observation(env.sideView(RED))
    assert EndgameRepresentation().observationSpace().contains(observation)
    assert observation[THREAT_CELLS][5, 3, OWN] == 1
