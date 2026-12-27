"""The tactics representation (connectfour/tactics_representation.py): the
threats and each column's forks two moves ahead, from the seat's board."""

import numpy as np

from connectfour.column_forks import allowsAFork, forks
from connectfour.connect_four_game import ConnectFourGame
from connectfour.connect_four_side import ConnectFourSide
from connectfour.tactics_representation import FORKS, TacticsRepresentation
from connectfour.threats_representation import THREATS

GAME = ConnectFourGame()
RED, YELLOW = ConnectFourSide.red, ConnectFourSide.yellow
MAKES, ALLOWS = 0, 1


def played(moves: list[int]):
    env = GAME.env("game", frozenset())
    env.reset(seed=0)
    for move in moves:
        env.step(move)
    return env


def test_it_adds_the_forks_to_the_threats_and_fits_its_space():
    observation = TacticsRepresentation().observation(played([1, 1, 2, 2]).sideView(RED))
    assert TacticsRepresentation().observationSpace().contains(observation)
    assert THREATS in observation and FORKS in observation


def test_a_seat_sees_the_fork_it_can_make():
    forksSeen = TacticsRepresentation().observation(played([1, 1, 2, 2]).sideView(RED))[FORKS]
    assert set(np.flatnonzero(forksSeen[MAKES])) <= {0, 3} and forksSeen[MAKES].any()


def test_the_other_seat_sees_the_drops_that_allow_that_fork():
    board = played([1, 1, 2]).sideView(YELLOW).board  # yellow to move; red's 1, 2 at the bottom
    allowed = TacticsRepresentation().observation(played([1, 1, 2]).sideView(YELLOW))[FORKS][ALLOWS]
    assert list(allowed) == [int(allowsAFork(board, column)) for column in range(7)]
    assert allowed.any()


def test_the_forks_agree_with_the_tactician_s_helpers_over_random_games():
    rng = np.random.default_rng(1)
    for _ in range(10):
        env = played([])
        while env.ended() is None:
            board = env.sideView(env.sideToMove()).board
            seen = TacticsRepresentation().observation(env.sideView(env.sideToMove()))[FORKS]
            for column in env.legalActions():
                assert seen[MAKES, column] == forks(board, column)
                assert seen[ALLOWS, column] == allowsAFork(board, column)
            env.step(int(rng.choice(env.legalActions())))
