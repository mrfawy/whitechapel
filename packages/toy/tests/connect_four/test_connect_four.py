"""Connect Four (toy/connect_four/): the symmetric test game, draws included."""

import random

import numpy as np
import pytest
from pettingzoo.test import api_test

from whitechapel.core.observation_keys import EPISODE_END, OBSERVATION
from whitechapel.core.play_episode import playEpisode
from whitechapel.core.policy_registry import POLICIES
from whitechapel.core.population import Population, populationsOf
from whitechapel.toy.connect_four.connect_four_board import CELLS, COLUMNS, ROWS
from whitechapel.toy.connect_four.connect_four_env import ConnectFourEnv
from whitechapel.toy.connect_four.connect_four_game import ConnectFourGame
from whitechapel.toy.connect_four.connect_four_graph import graphSpec
from whitechapel.toy.connect_four.connect_four_seat import ConnectFourSeat

RED, YELLOW = ConnectFourSeat.red, ConnectFourSeat.yellow
GAME = ConnectFourGame()
# a full board with no four in a row: columns in pairs of colours, the pairs alternating by row block
DRAWN = [0, 1, 0, 1, 0, 1, 1, 0, 1, 0, 1, 0, 2, 3, 2, 3, 2, 3, 3, 2, 3, 2, 3, 2,
         4, 5, 4, 5, 4, 5, 5, 4, 5, 4, 5, 4, 6, 6, 6, 6, 6, 6]  # fmt: skip


def played(moves: list[int]) -> ConnectFourEnv:
    env = ConnectFourEnv()
    env.reset(seed=0)
    for move in moves:
        env.step(move)
    return env


def test_the_env_keeps_the_pettingzoo_api():
    api_test(ConnectFourEnv(), num_cycles=60)


def test_the_game_is_symmetric_with_one_population_for_both_seats():
    assert GAME.symmetric and GAME.sides == (RED, YELLOW)
    assert populationsOf(GAME) == (Population("player", (RED, YELLOW)),)


@pytest.mark.parametrize(
    "moves",
    [
        [0, 0, 1, 1, 2, 2, 3],  # across
        [0, 1, 0, 1, 0, 1, 0],  # up
        [0, 1, 1, 2, 2, 3, 2, 3, 3, 6, 3],  # up the diagonal
        [3, 2, 2, 1, 1, 0, 1, 0, 0, 6, 0],  # down the diagonal
    ],
)
def test_four_in_a_row_wins_for_the_side_that_made_it(moves):
    env = played(moves)
    assert all(env.terminations.values())
    assert env.infos[RED][EPISODE_END].winner == RED and env.rewards[RED] == 1.0 and env.rewards[YELLOW] == -1.0


def test_a_full_board_without_four_in_a_row_is_a_draw_that_pays_nothing():
    env = played(DRAWN)
    assert len(DRAWN) == CELLS and all(env.terminations.values())
    assert env.infos[RED][EPISODE_END].winner is None
    assert env.rewards[RED] == env.rewards[YELLOW] == 0.0


def test_a_full_column_is_not_a_legal_move():
    env = played([0] * ROWS)
    assert 0 not in env.legalActions() and env.observe(RED)["action_mask"][0] == 0
    with pytest.raises(ValueError, match="full"):
        env.step(0)


def test_each_seat_sees_its_own_discs_first_and_knows_whether_it_moved_first():
    env = played([3])  # red's disc at the bottom of the middle column
    red, yellow = env.observe(RED)[OBSERVATION], env.observe(YELLOW)[OBSERVATION]
    assert red["cells"][3].tolist() == [1, 0] and yellow["cells"][3].tolist() == [0, 1]
    assert red["globals"][1] == 1 and yellow["globals"][1] == 0
    assert red["columns"][3, 0] == pytest.approx(1 / ROWS)


def test_the_greedy_bot_takes_a_win_and_blocks_one():
    rng = random.Random(0)
    greedy = POLICIES.make(RED, "greedy")
    assert greedy.act(played([0, 6, 1, 6, 2, 5]), rng) == 3  # red completes 0-1-2-3
    blocker = POLICIES.make(YELLOW, "greedy")
    assert blocker.act(played([0, 6, 1, 6, 2]), rng) == 3  # yellow blocks red's 0-1-2-3


def test_the_bots_play_either_seat_and_the_greedy_one_beats_the_random_one_from_both():
    for seat in (RED, YELLOW):
        assert {"greedy", "random"} <= set(POLICIES.names(seat))
    wins = 0
    for game in range(40):
        greedy = (RED, YELLOW)[game % 2]
        players = {seat: POLICIES.make(seat, "greedy" if seat == greedy else "random") for seat in (RED, YELLOW)}
        env = ConnectFourEnv()
        playEpisode(env, players, seed=game)
        wins += env.infos[RED][EPISODE_END].winner == greedy
    assert wins >= 34


def test_the_graph_has_a_node_per_cell_and_column_and_a_column_scores_each_move():
    spec = graphSpec()
    nextTo, inColumn = spec.relations
    assert spec is graphSpec() and spec is GAME.graph(RED) and spec is GAME.graph(YELLOW)
    assert inColumn.shape == (2, CELLS) and int(inColumn[1].max()) == CELLS + COLUMNS - 1
    assert nextTo.shape[0] == 2 and int(nextTo.max()) < CELLS
    assert np.all(nextTo[0] != nextTo[1])
    assert [h.nodeType for h in spec.heads] == ["column"] and spec.heads[0].actions == 1
