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
    assert {POLICIES.make(RED, "greedy").act(env, random.Random(seed)) for seed in range(10)} == {3}


def test_greedy_blocks_the_other_seats_win():
    env = played([0, 6, 1, 6, 2])  # red threatens 3; yellow, to move, has no win of its own
    assert {POLICIES.make(YELLOW, "greedy").act(env, random.Random(seed)) for seed in range(10)} == {3}


def test_greedy_as_yellow_takes_its_win():
    env = played([0, 4, 0, 5, 1, 6, 1])  # yellow's 4, 5, 6 at the bottom: 3 wins; red has no threat
    assert {POLICIES.make(YELLOW, "greedy").act(env, random.Random(seed)) for seed in range(10)} == {3}


def test_greedy_as_red_blocks_yellows_win():
    env = played([0, 4, 0, 5, 1, 6])  # yellow threatens 3; red, to move, has no win of its own
    assert {POLICIES.make(RED, "greedy").act(env, random.Random(seed)) for seed in range(10)} == {3}


def test_greedy_beats_random_from_either_seat():
    env = GAME.env("game", frozenset())
    for greedy in (RED, YELLOW):
        players = {greedy: POLICIES.make(greedy, "greedy"), greedy.opponent: POLICIES.make(greedy.opponent, "random")}
        won = sum(playEpisode(env, players, seed).rewards[greedy] > 0 for seed in range(20))
        assert won >= 14  # most games: one move ahead is far better than none


def test_careful_takes_a_win_and_blocks_from_either_seat():
    redWins = played([0, 0, 1, 1, 2, 6])  # red to move, 3 wins for red
    yellowBlocks = played([0, 6, 1, 6, 2])  # yellow to move, red threatens 3
    yellowWins = played([0, 1, 0, 1, 6, 1, 5])  # yellow to move, its three in column 1
    for env, seat in ((redWins, RED), (yellowBlocks, YELLOW)):
        assert {POLICIES.make(seat, "careful").act(env, random.Random(seed)) for seed in range(10)} == {3}
    assert yellowWins.sideToMove() is YELLOW
    assert {POLICIES.make(YELLOW, "careful").act(yellowWins, random.Random(seed)) for seed in range(10)} == {1}


def test_careful_beats_greedy_from_either_seat():
    env = GAME.env("game", frozenset())
    for careful in (RED, YELLOW):
        players = {
            careful: POLICIES.make(careful, "careful"),
            careful.opponent: POLICIES.make(careful.opponent, "greedy"),
        }
        rewards = [playEpisode(env, players, seed).rewards[careful] for seed in range(40)]
        won, lost = sum(reward > 0 for reward in rewards), sum(reward < 0 for reward in rewards)
        assert won > lost  # both take wins and block; careful never plays under the other's win


def test_tactician_makes_a_fork():
    env = played([1, 1, 2, 2])  # red's 1, 2 at the bottom, 0 and 3 open beside them: 3 (or 0) makes two wins
    assert env.sideToMove() is RED
    assert {POLICIES.make(RED, "tactician").act(env, random.Random(seed)) for seed in range(10)} <= {0, 3}


def test_tactician_beats_careful_from_either_seat():
    env = GAME.env("game", frozenset())
    for tactician in (RED, YELLOW):
        players = {
            tactician: POLICIES.make(tactician, "tactician"),
            tactician.opponent: POLICIES.make(tactician.opponent, "careful"),
        }
        won = sum(playEpisode(env, players, seed).rewards[tactician] > 0 for seed in range(40))
        assert won >= 22  # most games: it sets forks careful can't see coming


def test_searcher_takes_a_win_and_blocks_from_either_seat():
    for env, seat, column in (
        (played([0, 0, 1, 1, 2, 6]), RED, 3),
        (played([0, 1, 0, 1, 6, 1, 5]), YELLOW, 1),
        (played([0, 6, 1, 6, 2]), YELLOW, 3),
    ):
        assert {POLICIES.make(seat, "searcher").act(env, random.Random(seed)) for seed in range(3)} == {column}


def test_searcher_beats_random_from_either_seat():
    env = GAME.env("game", frozenset())
    for searcher in (RED, YELLOW):
        players = {
            searcher: POLICIES.make(searcher, "searcher"),
            searcher.opponent: POLICIES.make(searcher.opponent, "random"),
        }
        assert all(playEpisode(env, players, seed).rewards[searcher] > 0 for seed in range(4))
