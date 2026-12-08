"""Letters from Whitechapel as the trainer sees it (env/rl/whitechapel_game.py)."""

import argparse
import pickle

import pytest

from packages.env.tests.rl.whitechapel import GAME
from whitechapel.core.episode_end import EpisodeEnd
from whitechapel.core.load_game import loadGame
from whitechapel.core.metrics import WIN
from whitechapel.core.warm_up import WarmUp
from whitechapel.env.rl.outcome import Outcome
from whitechapel.env.rl.reads import BELIEF
from whitechapel.env.rl.reward_config import RewardConfig
from whitechapel.env.rl.side import Side
from whitechapel.env.rl.whitechapel_game import ARREST, WhitechapelGame


def test_the_sides_episodes_and_metrics_jack_first_and_the_whole_game_last():
    assert GAME.sides == (Side.jack, Side.police) and GAME.side("police") is Side.police
    assert GAME.episodes == ("night", "game") and GAME.metrics == (WIN, ARREST)
    with pytest.raises(ValueError):
        GAME.side("detective")
    assert pickle.loads(pickle.dumps(GAME)).sides == GAME.sides  # it goes to worker processes


def test_each_side_warms_up_by_copying_its_sensible_bot_against_varied_opponents():
    assert GAME.warmUp(Side.jack) == WarmUp("evasive", ("heuristic", "random"), decisions=40_000)
    police = GAME.warmUp(Side.police)
    assert police == WarmUp("heuristic", ("evasive", "shortest_path", "wander"), decisions=60_000, keep=0.25)
    for side in GAME.sides:
        warmUp = GAME.warmUp(side)
        assert warmUp.teacher in GAME.bots(side) and set(warmUp.opponents) <= set(GAME.bots(side.opponent))


def test_the_reference_bots_are_the_sensible_ones():
    assert (GAME.referenceBot(Side.jack), GAME.referenceBot(Side.police)) == ("evasive", "heuristic")


def test_only_the_police_observe_the_belief_and_the_env_runs_it_only_when_read():
    assert GAME.observationReads(Side.police) == {BELIEF} and not GAME.observationReads(Side.jack)
    assert GAME.env("game", frozenset({BELIEF})).policeBelief
    plain = GAME.env("night", frozenset())
    assert not plain.policeBelief and plain.rewardConfig == RewardConfig().withoutBelief()  # nothing to shape with


def test_an_episode_ends_with_its_winner_and_whether_jack_was_arrested():
    arrested = GAME.episodeEnd({"winner": Side.police, "outcome": Outcome.JACK_ARRESTED})
    assert arrested == EpisodeEnd(Side.police, frozenset({ARREST}))
    assert GAME.episodeEnd({"winner": Side.jack, "outcome": Outcome.JACK_ESCAPED}) == EpisodeEnd(Side.jack)


def test_the_reward_options_become_the_games_rewards():
    parser = argparse.ArgumentParser()
    GAME.addRewardArguments(parser)
    assert GAME.rewardsFrom(parser.parse_args([])) == GAME.defaultRewards() == RewardConfig()
    rewards = GAME.rewardsFrom(parser.parse_args(["--jack-distance", "0.5"]))
    assert rewards == RewardConfig(jackDistance=0.5) and rewards.gamma(Side.police) == RewardConfig().gammaPolice


def test_the_config_files_name_loads_the_game():
    assert isinstance(loadGame("whitechapel"), WhitechapelGame)


def test_its_module_and_class_load_the_game():
    assert isinstance(loadGame("whitechapel.env.rl.whitechapel_game:WhitechapelGame"), WhitechapelGame)
