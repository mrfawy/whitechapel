"""Connect Four's environment (connectfour/connect_four_env.py): PettingZoo's
connect_four_v3, its games the same move for move, adapted to the framework."""

import pickle
import random

import numpy as np
import pytest
from pettingzoo.classic.connect_four.connect_four import raw_env
from pettingzoo.test import api_test

from connectfour.connect_four_env import ConnectFourEnv
from connectfour.connect_four_game import ConnectFourGame
from connectfour.connect_four_side import ConnectFourSide
from thoth.core.episode_end import EpisodeEnd
from thoth.core.metrics import WIN
from thoth.core.observation_keys import ACTION_MASK, EPISODE_END, OBSERVATION, OUTCOME_REWARD
from thoth.core.policy_registry import POLICIES
from thoth.core.represented_side import RepresentedSide

GAME = ConnectFourGame()
RED, YELLOW = ConnectFourSide.red, ConnectFourSide.yellow
# a whole game that fills the board without four in a row: a draw
DRAWN = [3, 3, 0, 2, 5, 4, 5, 6, 4, 2, 2, 3, 3, 5, 5, 2, 2, 4, 3, 3, 1, 1, 2, 1, 5, 5, 0, 4, 0, 4, 4, 6, 6, 6, 6, 0]
DRAWN += [1, 0, 6, 0, 1, 1]


def played(moves: list[int]) -> ConnectFourEnv:
    env = GAME.env("game", frozenset())
    env.reset(seed=0)
    for move in moves:
        env.step(move)
    return env


def test_it_is_a_symmetric_game_of_one_episode_with_its_bots_for_either_seat():
    assert GAME.symmetric and GAME.sides == (RED, YELLOW) and GAME.name == "connect_four"
    assert GAME.episodes == ("game",) and GAME.metrics == (WIN,) and RepresentedSide(RED).actorGraph() is None
    assert POLICIES.names(RED) == POLICIES.names(YELLOW) == ["careful", "greedy", "random", "searcher", "tactician"]
    assert pickle.loads(pickle.dumps(GAME.env("game", frozenset()))).possible_agents == [RED, YELLOW]


def test_the_env_keeps_the_pettingzoo_api():
    api_test(ConnectFourEnv(), num_cycles=100)


def test_its_games_are_pettingzoos_move_for_move():
    rng = random.Random(7)
    for seed in range(5):
        ours, theirs = GAME.env("game", frozenset()), raw_env()
        ours.reset(seed=seed)
        theirs.reset(seed=seed)
        while not all(theirs.terminations.values()):
            agent = theirs.agent_selection
            seat = ConnectFourSide.red if agent == "player_0" else ConnectFourSide.yellow
            assert ours.agent_selection == seat
            for side, name in ((RED, "player_0"), (YELLOW, "player_1")):
                expected = theirs.observe(name)
                assert np.array_equal(ours.observe(side)[OBSERVATION]["board"], expected["observation"])
                assert np.array_equal(ours.observe(side)[ACTION_MASK], expected["action_mask"])
            move = rng.choice(np.flatnonzero(theirs.observe(agent)["action_mask"]).tolist())
            ours.step(move)
            theirs.step(move)
        assert all(ours.terminations.values())
        assert [ours.rewards[RED], ours.rewards[YELLOW]] == [theirs.rewards["player_0"], theirs.rewards["player_1"]]


def test_four_in_a_row_wins():
    env = played([0, 6, 1, 6, 2, 6, 3])  # red's bottom row
    assert env.infos[RED][EPISODE_END] == EpisodeEnd(RED) and env.rewards == {RED: 1.0, YELLOW: -1.0}


def test_a_full_board_without_four_in_a_row_is_a_draw_that_pays_neither_seat():
    env = played(DRAWN)
    assert len(DRAWN) == 42 and all(cell != 0 for cell in env.cells())
    assert env.infos[YELLOW][EPISODE_END] == EpisodeEnd(None)
    assert env.rewards == {RED: 0.0, YELLOW: 0.0} and env.infos[RED][OUTCOME_REWARD] == 0.0


def test_a_full_column_is_illegal_and_refused():
    env = played([0, 0, 0, 0, 0, 0])
    assert 0 not in env.legalActions()
    with pytest.raises(ValueError, match="column 0 is full"):
        env.step(0)


def test_either_seat_sees_its_own_pieces_first():
    env = played([3])
    red, yellow = (env.observe(seat)[OBSERVATION]["board"] for seat in (RED, YELLOW))
    assert red[5, 3].tolist() == [1, 0] and yellow[5, 3].tolist() == [0, 1]
