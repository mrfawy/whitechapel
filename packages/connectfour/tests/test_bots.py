"""Connect Four's bots (connectfour/random_bot.py, connectfour/greedy_bot.py)."""

import random

from connectfour.connect_four_game import ConnectFourGame
from connectfour.connect_four_side import ConnectFourSide
from thoth.core.play_episode import playEpisode
from thoth.core.policy_registry import POLICIES

GAME = ConnectFourGame()
RED, YELLOW = ConnectFourSide.red, ConnectFourSide.yellow


def played(moves: list[int]):
    env = GAME.env("game", frozenset())
    env.reset(seed=0)
    for move in moves:
        env.step(move)
    return env


def test_greedy_takes_a_win_when_it_has_one():
    env = played([0, 0, 1, 1, 2, 6])  # red's 0, 1, 2 at the bottom: 3 wins
    assert env.winningColumns(RED) == [3]
    assert {POLICIES.make(RED, "greedy").act(env, random.Random(seed)) for seed in range(10)} == {3}


def test_greedy_blocks_the_other_seats_win():
    env = played([0, 6, 1, 6, 2])  # red threatens 3; yellow, to move, has no win of its own
    assert env.winningColumns(YELLOW) == [] and env.winningColumns(RED) == [3]
    assert {POLICIES.make(YELLOW, "greedy").act(env, random.Random(seed)) for seed in range(10)} == {3}


def test_greedy_as_yellow_takes_its_win():
    env = played([0, 4, 0, 5, 1, 6, 1])  # yellow's 4, 5, 6 at the bottom: 3 wins; red has no threat
    assert env.winningColumns(YELLOW) == [3]
    assert {POLICIES.make(YELLOW, "greedy").act(env, random.Random(seed)) for seed in range(10)} == {3}


def test_greedy_as_red_blocks_yellows_win():
    env = played([0, 4, 0, 5, 1, 6])  # yellow threatens 3; red, to move, has no win of its own
    assert env.winningColumns(RED) == [] and env.winningColumns(YELLOW) == [3]
    assert {POLICIES.make(RED, "greedy").act(env, random.Random(seed)) for seed in range(10)} == {3}


def test_greedy_beats_random_from_either_seat():
    env = GAME.env("game", frozenset())
    for greedy in (RED, YELLOW):
        players = {greedy: POLICIES.make(greedy, "greedy"), greedy.opponent: POLICIES.make(greedy.opponent, "random")}
        won = sum(playEpisode(env, players, seed).rewards[greedy] > 0 for seed in range(20))
        assert won >= 14  # most games: one move ahead is far better than none
