"""Connect Four's oracle (connectfour/solver_oracle.py): perfect play, by which
the seat that moves first wins, and only from the centre column."""

import random

from connectfour.connect_four_game import ConnectFourGame
from connectfour.connect_four_side import ConnectFourSide
from thoth.core.oracle_registry import ORACLES
from thoth.core.play_episode import playEpisode
from thoth.core.testing.present import present

GAME = ConnectFourGame()
RED, YELLOW = ConnectFourSide.red, ConnectFourSide.yellow
CENTRE = 3


def test_the_oracle_opens_in_the_centre_the_one_first_move_that_wins():
    env = GAME.env("game", frozenset())
    env.reset(seed=0)
    oracle = present(ORACLES.oracle(RED))
    assert {oracle.act(env, random.Random(seed)) for seed in range(5)} == {CENTRE}


def test_the_oracle_that_moves_first_beats_the_oracle_every_game():
    env = GAME.env("game", frozenset())
    players = {RED: present(ORACLES.oracle(RED)), YELLOW: present(ORACLES.oracle(YELLOW))}
    assert all(playEpisode(env, players, seed).rewards[RED] > 0 for seed in range(4))
