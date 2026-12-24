"""The toy game (the toy package): what the trainer's and the networks' tests rely on."""

import pickle
import random
from typing import Any, cast

import pytest
from pettingzoo.test import api_test

from whitechapel.core.config_options import optionFields
from whitechapel.core.episode_end import EpisodeEnd
from whitechapel.core.metrics import WIN
from whitechapel.core.observation_keys import EPISODE_END
from whitechapel.core.play_episode import playEpisode
from whitechapel.core.policy_registry import POLICIES
from whitechapel.core.warm_up import WarmUp
from whitechapel.toy.toy import GAME
from whitechapel.toy.toy_board import DISTANCES, NODES, ROUNDS
from whitechapel.toy.toy_env import TRAIL, ToyEnv
from whitechapel.toy.toy_game import CATCH
from whitechapel.toy.toy_rewards import ToyRewards
from whitechapel.toy.toy_side import ToySide


def test_the_sides_episodes_and_metrics_the_runner_first_and_the_whole_game_last():
    assert GAME.sides == (ToySide.runner, ToySide.chaser) and GAME.side("chaser") is ToySide.chaser
    assert GAME.episodes == ("short", "full") and GAME.metrics == (WIN, CATCH)
    with pytest.raises(ValueError):
        GAME.side("referee")
    assert pickle.loads(pickle.dumps(GAME)).sides == GAME.sides  # it goes to worker processes


def test_the_env_keeps_the_pettingzoo_api():
    api_test(ToyEnv(trail=True), num_cycles=50)


def test_the_bots_register_by_side_and_name_and_the_warm_ups_record_as_the_game_says():
    assert POLICIES.names(ToySide.runner) == ["greedy", "random"]
    assert POLICIES.names(ToySide.chaser) == ["greedy", "oracle", "random", "tracker"]  # oracle: a benchmark
    for side in GAME.sides:
        assert all(POLICIES.make(side, name).side == side for name in POLICIES.names(side))
    assert (GAME.warmUp(ToySide.runner), GAME.warmUp(ToySide.chaser)) == (WarmUp(300), WarmUp(200, keep=0.5))
    with pytest.raises(ValueError, match="greedy"):
        POLICIES.make(ToySide.runner, "tracker")


def test_only_the_chaser_observes_the_trail_and_the_env_keeps_it_only_when_read():
    assert GAME.observationReads(ToySide.chaser) == {TRAIL} and not GAME.observationReads(ToySide.runner)
    reads = [POLICIES.make(ToySide.chaser, name).reads for name in POLICIES.names(ToySide.chaser)]
    assert reads == [set(), set(), set(), {TRAIL}]
    plain = GAME.env("short", frozenset())
    plain.reset(seed=1)
    plain.observe(ToySide.runner)
    with pytest.raises(RuntimeError, match="trail"):
        plain.observe(ToySide.chaser)
    assert GAME.env("full", frozenset({TRAIL})).keepsTrail


def test_an_episode_ends_with_its_winner_and_whether_the_runner_was_caught():
    env = ToyEnv(rounds=2)
    env.reset(seed=1)
    assert env.ended() is None
    env.positions[ToySide.runner] = env.home
    assert env.ended() == (EpisodeEnd(ToySide.runner), {"caught": False})
    env.positions[ToySide.runner] = env.positions[ToySide.chaser]
    assert env.ended() == (EpisodeEnd(ToySide.chaser, frozenset({CATCH})), {"caught": True})
    env.reset(seed=1)
    env.round = 2  # the runner ran out of rounds
    assert env.ended() == (EpisodeEnd(ToySide.chaser), {"caught": False})


def test_a_sides_reward_keys_set_its_own_fields_and_the_games_keys_pass_through():
    assert GAME.rewardsFor(ToySide.chaser, {}) == GAME.defaultRewards() == ToyRewards()
    runner = GAME.rewardsFor(ToySide.runner, {"shaper": "home", "gamma": 0.9, "outcome": 2.0})
    assert runner == ToyRewards(runnerShaper="home", gammaRunner=0.9, outcome=2.0)
    assert GAME.rewardsFor(ToySide.chaser, {"gamma": 0.8}).gamma(ToySide.chaser) == 0.8
    assert [f.name for f in optionFields(GAME.rewardOptions().side)] == ["gamma", "shaper"]
    with pytest.raises(ValueError, match="chaser's rewards have no distance"):
        GAME.rewardsFor(ToySide.chaser, {"distance": 0.5})


def test_each_side_has_its_shapers_by_name_and_refuses_another():
    assert GAME.rewardsFor(ToySide.chaser, {"shaper": "pursuit"}).shaper(ToySide.chaser) == "pursuit"
    with pytest.raises(ValueError, match="the chaser has no shaper 'home': its shapers are none, pursuit"):
        GAME.rewardsFor(ToySide.chaser, {"shaper": "home"})  # the runner's
    with pytest.raises(TypeError, match="ToyRewards"):
        GAME.env("short", frozenset(), rewards=cast(Any, object()))  # not a game's rewards, on purpose


@pytest.mark.parametrize("episode", GAME.episodes)
def test_games_are_legal_end_within_their_rounds_and_replay_from_their_seed(episode):
    env = GAME.env(episode, frozenset({TRAIL}))
    for seed in range(30):
        players = {
            ToySide.runner: POLICIES.make(ToySide.runner, "random"),
            ToySide.chaser: POLICIES.make(ToySide.chaser, "tracker"),
        }
        played = playEpisode(env, players, seed)
        assert len(played.actions) <= 2 * ROUNDS[episode] and env.round <= ROUNDS[episode]
        end = env.infos[ToySide.runner][EPISODE_END]
        assert played.rewards[end.winner] == 1.0 and played.rewards[end.winner.opponent] == -1.0
        assert playEpisode(env, players, seed) == played


def test_the_runner_never_steps_onto_the_chaser_and_staying_is_legal():
    env = ToyEnv()
    env.reset(seed=4)
    rng = random.Random(4)
    while not all(env.terminations.values()):
        side = env.agent_selection
        here = env.positions[side]
        legal = env.legalActions()
        assert here in legal and all(DISTANCES[here][move] <= 1 for move in legal)
        if side == ToySide.runner:
            assert env.positions[ToySide.chaser] not in legal
        with pytest.raises(ValueError, match="illegal"):
            env.step(next(node for node in range(NODES) if node not in legal))
        env.step(rng.choice(legal))


def test_greedy_bots_beat_random_ones():
    def runnerRate(runner: str, chaser: str) -> float:
        env = GAME.env("full", frozenset({TRAIL}))
        names = ((ToySide.runner, runner), (ToySide.chaser, chaser))
        players = {side: POLICIES.make(side, name) for side, name in names}
        wins = 0
        for seed in range(100):
            playEpisode(env, players, seed)
            wins += env.infos[ToySide.runner][EPISODE_END].winner == ToySide.runner
        return wins / 100

    assert runnerRate("greedy", "random") > runnerRate("random", "random") + 0.3
    assert runnerRate("random", "greedy") < runnerRate("random", "random") - 0.1


@pytest.mark.parametrize("shapers", [{"runnerShaper": "home"}, {"chaserShaper": "pursuit"}])
def test_a_shaping_moves_reward_earlier_but_never_adds_any(shapers):
    # potential-based, and the potential returns at the end to where the side's first decision had it: the game
    # totals what it would without the shaping, which is paid on the way
    env = ToyEnv(rewards=ToyRewards(gammaRunner=1.0, gammaChaser=1.0, **shapers))
    plain = ToyEnv()
    for seed in range(20):
        shaped = playEpisode(env, {s: POLICIES.make(s, "greedy") for s in GAME.sides}, seed)
        unshaped = playEpisode(plain, {s: POLICIES.make(s, "greedy") for s in GAME.sides}, seed)
        assert shaped.actions == unshaped.actions
        assert shaped.rewards == pytest.approx(unshaped.rewards)


def test_every_toy_action_is_a_move():
    env = GAME.env("full", frozenset())
    assert {GAME.actionKind(env, side, action) for side in ToySide for action in range(4)} == {"move"}


def test_a_game_the_env_drew_the_seed_of_is_the_same_game_again_from_that_seed():
    env = ToyEnv()
    env.reset(seed=1)
    env.reset()
    drawn = (env.home, dict(env.positions))
    again = ToyEnv()
    again.reset(seed=env.gameSeed())
    assert (again.home, again.positions) == drawn
