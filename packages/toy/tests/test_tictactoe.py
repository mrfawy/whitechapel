"""The toy tic-tac-toe (toychase/tictactoe_game.py): a symmetric game that can end in a draw."""

import pickle

import pytest
from pettingzoo.test import api_test

from thoth.core.episode_end import EpisodeEnd
from thoth.core.metrics import WIN
from thoth.core.observation_keys import EPISODE_END, OBSERVATION, OUTCOME_REWARD
from thoth.core.outcome_rewards import OutcomeRewards
from thoth.core.play_episode import playEpisode
from thoth.core.policy_registry import POLICIES
from toychase.ordered_cells import DRAWING, OrderedCells
from toychase.tictactoe_env import TicTacToeEnv
from toychase.tictactoe_side import TicTacToeSide
from toychase.toy import TICTACTOE

CROSS, NOUGHT = TicTacToeSide.cross, TicTacToeSide.nought


def test_it_is_a_symmetric_game_of_one_episode_measured_by_its_win_rate():
    assert TICTACTOE.symmetric and TICTACTOE.sides == (CROSS, NOUGHT)
    assert TICTACTOE.episodes == ("game",) and TICTACTOE.metrics == (WIN,)
    assert pickle.loads(pickle.dumps(TICTACTOE)).sides == TICTACTOE.sides  # it goes to worker processes
    assert POLICIES.names(CROSS) == POLICIES.names(NOUGHT) == ["random"]


def test_the_env_keeps_the_pettingzoo_api():
    api_test(TicTacToeEnv(), num_cycles=50)


def test_a_line_of_three_wins():
    env = TICTACTOE.env("game", frozenset())
    played = playEpisode(env, {CROSS: OrderedCells(CROSS, (0, 1, 2)), NOUGHT: OrderedCells(NOUGHT, (3, 4))}, seed=0)
    assert env.infos[CROSS][EPISODE_END] == EpisodeEnd(CROSS)
    assert played.rewards == {CROSS: 1.0, NOUGHT: -1.0}


def test_a_full_board_without_a_line_is_a_draw_that_pays_neither_seat():
    env = TICTACTOE.env("game", frozenset())
    players = {seat: OrderedCells(seat, cells) for seat, cells in DRAWING.items()}
    played = playEpisode(env, players, seed=0)
    assert len(played.actions) == 9 and env.infos[CROSS][EPISODE_END] == EpisodeEnd(None)
    assert played.rewards == {CROSS: 0.0, NOUGHT: 0.0} and env.infos[NOUGHT][OUTCOME_REWARD] == 0.0


def test_either_seat_sees_the_board_from_its_own_side():
    env = TICTACTOE.env("game", frozenset())
    env.reset(seed=0)
    env.step(4)
    cross, nought = (env.observe(seat)[OBSERVATION]["cells"] for seat in (CROSS, NOUGHT))
    assert cross[4].tolist() == [1, 0] and nought[4].tolist() == [0, 1]


def test_its_rewards_are_set_by_their_keys_and_refuse_others():
    assert TICTACTOE.rewardsFor(CROSS, {"outcome": 2.0, "gamma": 0.9}) == OutcomeRewards(outcome=2.0, discount=0.9)
    assert TICTACTOE.rewardsFor(NOUGHT, {}).gamma(NOUGHT) == OutcomeRewards().discount
    with pytest.raises(ValueError, match="no shaper"):
        TICTACTOE.rewardsFor(CROSS, {"shaper": "none"})
