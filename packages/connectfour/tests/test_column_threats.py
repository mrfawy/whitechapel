"""Each column's threats one move ahead (connectfour/column_threats.py), from
a seat's board, checked against the environment's own rules."""

import numpy as np

from connectfour.column_threats import GIVES_A_WIN, OTHER_WIN, OWN_WIN, columnThreats
from connectfour.connect_four_game import ConnectFourGame
from connectfour.connect_four_side import ConnectFourSide
from connectfour.threats_representation import THREATS, ThreatsRepresentation

GAME = ConnectFourGame()
RED, YELLOW = ConnectFourSide.red, ConnectFourSide.yellow


def played(moves: list[int]):
    env = GAME.env("game", frozenset())
    env.reset(seed=0)
    for move in moves:
        env.step(move)
    return env


def threats(moves: list[int], seat: ConnectFourSide) -> np.ndarray:
    return columnThreats(played(moves).sideView(seat).board)


def test_the_empty_board_has_no_threats():
    assert not threats([], RED).any()


def test_a_seat_sees_its_own_win_and_the_other_sees_it_to_block():
    moves = [0, 6, 1, 6, 2]  # red's 0, 1, 2 at the bottom: 3 wins for red
    assert list(np.flatnonzero(threats(moves, RED)[OWN_WIN])) == [3]
    assert list(np.flatnonzero(threats(moves, YELLOW)[OTHER_WIN])) == [3]
    assert not threats(moves, YELLOW)[OWN_WIN].any()


def test_a_vertical_win_is_seen():
    moves = [0, 6, 0, 6, 0]  # red's three in column 0
    assert list(np.flatnonzero(threats(moves, RED)[OWN_WIN])) == [0]


def test_a_diagonal_win_is_seen():
    moves = [0, 1, 1, 2, 3, 2, 2, 3, 3, 6]  # red on (5,0), (4,1), (3,2): (2,3) completes it
    assert 3 in np.flatnonzero(threats(moves, RED)[OWN_WIN])


def test_a_drop_under_the_others_win_is_seen():
    board = np.zeros((6, 7, 2), dtype=np.int8)
    board[4, 0:3, 1] = 1  # the other's three on row 4, (4, 3) empty
    board[5, 0:3, 0] = 1  # the seat's own under them, (5, 3) empty: a drop there lands under the win
    found = columnThreats(board)
    assert list(np.flatnonzero(found[GIVES_A_WIN])) == [3]
    assert not found[OTHER_WIN].any()


def wins(moves: list[int]) -> list[int]:
    """The columns where the seat to move after `moves` wins at once, by PettingZoo's
    own rules: the game played again with each of them."""
    env = played(moves)
    mover = env.sideToMove()
    return [column for column in env.legalActions() if wonBy(played([*moves, column]), mover)]


def wonBy(env, seat: ConnectFourSide) -> bool:
    end = env.ended()
    return end is not None and end[0].winner == seat


def test_the_threats_agree_with_the_environment_over_random_games():
    """The seat to move's wins are checked against the game itself; the other
    seat's, which it can't play now, are the same cells seen from its board."""
    rng = np.random.default_rng(0)
    for _ in range(50):
        moves: list[int] = []
        env = played(moves)
        while env.ended() is None:
            mover = columnThreats(env.sideView(env.sideToMove()).board)
            other = columnThreats(env.sideView(env.sideToMove().opponent).board)
            assert list(np.flatnonzero(mover[OWN_WIN])) == wins(moves)
            assert (other[OWN_WIN] == mover[OTHER_WIN]).all()
            assert (other[OTHER_WIN] == mover[OWN_WIN]).all()
            moves.append(int(rng.choice(env.legalActions())))
            env.step(moves[-1])


def test_the_representation_adds_the_threats_to_the_board():
    env = played([0, 6, 1, 6, 2])
    observation = ThreatsRepresentation().observation(env.sideView(YELLOW))
    assert ThreatsRepresentation().observationSpace().contains(observation)
    assert list(np.flatnonzero(observation[THREATS][OTHER_WIN])) == [3]
