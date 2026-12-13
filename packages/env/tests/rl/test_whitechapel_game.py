"""Letters from Whitechapel as the trainer sees it (env/rl/whitechapel_game.py)."""

import argparse
import pickle
from dataclasses import fields, replace

import pytest

from packages.env.tests.rl.whitechapel import GAME
from whitechapel.core.config_options import addOptions, optionFields, optionsOf
from whitechapel.core.episode_end import EpisodeEnd
from whitechapel.core.load_game import loadGame
from whitechapel.core.metrics import WIN
from whitechapel.core.observation_keys import EPISODE_END
from whitechapel.core.policy_registry import registeredPolicy
from whitechapel.core.testing.bounded import steps
from whitechapel.core.warm_up import WarmUp
from whitechapel.env.rl.env import WhitechapelEnv
from whitechapel.env.rl.outcome import Outcome
from whitechapel.env.rl.reads import BELIEF
from whitechapel.env.rl.reward_config import RewardConfig
from whitechapel.env.rl.side import Side
from whitechapel.env.rl.whitechapel_game import ARREST, WhitechapelGame
from whitechapel.env.rl.whole_game import playWholeGame


def test_the_sides_episodes_and_metrics_jack_first_and_the_whole_game_last():
    assert GAME.sides == (Side.jack, Side.police) and GAME.side("police") is Side.police
    assert GAME.episodes == ("night", "game") and GAME.metrics == (WIN, ARREST)
    with pytest.raises(ValueError):
        GAME.side("detective")
    assert pickle.loads(pickle.dumps(GAME)).sides == GAME.sides  # it goes to worker processes


def test_each_sides_warm_up_records_as_many_decisions_as_its_games_need():
    assert GAME.warmUp(Side.jack) == WarmUp(decisions=40_000)
    assert GAME.warmUp(Side.police) == WarmUp(decisions=60_000, keep=0.25)  # ~290 decisions a game, much alike


def test_only_the_police_observe_the_belief_and_the_env_runs_it_only_when_read():
    assert GAME.observationReads(Side.police) == {BELIEF} and not GAME.observationReads(Side.jack)
    assert GAME.env("game", frozenset({BELIEF})).policeBelief
    plain = GAME.env("night", frozenset())
    assert not plain.policeBelief and plain.rewardConfig == RewardConfig().withoutBelief()  # nothing to shape with


def test_an_episode_ends_with_its_winner_and_whether_jack_was_arrested():
    seen = {}
    for seed in steps(40):  # random police against a Jack heading straight home: both endings come up soon
        env = WhitechapelEnv()
        jack, police = registeredPolicy(Side.jack, "shortest_path"), registeredPolicy(Side.police, "random")
        playWholeGame(env, jack, police, seed)
        info = env.infos[Side.jack]
        seen[info["outcome"]] = info[EPISODE_END]
        if {Outcome.JACK_ARRESTED, Outcome.JACK_ESCAPED} <= set(seen):
            break
    assert seen[Outcome.JACK_ARRESTED] == EpisodeEnd(Side.police, frozenset({ARREST}))
    assert seen[Outcome.JACK_ESCAPED] == EpisodeEnd(Side.jack)


def test_every_reward_weight_and_discount_is_an_option():
    assert optionFields(RewardConfig) == list(fields(RewardConfig)) and GAME.defaultRewards() == RewardConfig()
    parser = argparse.ArgumentParser()
    addOptions(parser, RewardConfig)
    args = parser.parse_args(["--jack-distance", "0.5", "--gamma-police", "0.99"])
    rewards = replace(GAME.defaultRewards(), **optionsOf(RewardConfig, args))
    assert rewards == RewardConfig(jackDistance=0.5, gammaPolice=0.99) and rewards.gamma(Side.police) == 0.99


def test_the_config_files_name_loads_the_game():
    assert isinstance(loadGame("whitechapel"), WhitechapelGame)


def test_its_module_and_class_load_the_game():
    assert isinstance(loadGame("whitechapel.env.rl.whitechapel_game:WhitechapelGame"), WhitechapelGame)
