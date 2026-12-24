"""One side learning against frozen opponents (train/single_agent_env.py, doc/rl-review.md R6.3)."""

import pickle

import numpy as np
import pytest

from packages.train.tests.toy_learner import toyEnv
from whitechapel.agents.checkpoint import Checkpoint
from whitechapel.agents.networks import NetworkSpec
from whitechapel.core.metrics import WIN
from whitechapel.toy.fixed_policy import FixedPolicy
from whitechapel.toy.toy import GAME
from whitechapel.toy.toy_board import DISTANCES
from whitechapel.toy.toy_env import TRAIL, ToyEnv
from whitechapel.toy.toy_side import ToySide
from whitechapel.train.env_settings import EnvSettings
from whitechapel.train.policy_mix import PolicyMix
from whitechapel.train.single_agent_env import SingleAgentEnv
from whitechapel.train.weighted_opponent import WeightedOpponent


def opponents(side: ToySide, *specs: str) -> PolicyMix:
    """`side`'s policies of these specs, an even mix, as a training run makes them."""
    return PolicyMix.of(GAME, side, [WeightedOpponent(spec) for spec in specs])


def learner(side: ToySide, opponent: str = "random", episode: str = "full", fixedSeed: int | None = None):
    """`side` learning against the other side's `opponent`, as a training run's envs do."""
    return SingleAgentEnv(GAME, side, opponents(side.opponent, opponent), EnvSettings(episode, fixedSeed))


@pytest.mark.parametrize("side", [ToySide.runner, ToySide.chaser])
def test_learner_only_sees_its_own_turns(side):
    env = learner(side, episode="short")
    obs, _ = env.reset(seed=1)
    rng = np.random.default_rng(1)
    for _ in range(500):
        assert env.env.agent_selection == side and obs["action_mask"].sum() > 0
        obs, reward, done, trunc, info = env.step(rng.choice(np.flatnonzero(obs["action_mask"])))
        if done:
            assert info["won"] in (0.0, 1.0) and env.tally.games == 1
            assert info["won"] == env.tally.rate(WIN, side)  # the info is the learner's
            assert abs(reward) >= 0.5  # the +-1 outcome is in the last reward
            return
        assert info == {"won": 0.0}  # the same keys on every step
    pytest.fail("episode didn't end")


def test_fixed_seed_replays_the_same_game():
    # the pipeline check (R6.1) needs every episode to be the same game
    env = learner(ToySide.runner, episode="short", fixedSeed=3)
    games = []
    for _ in range(3):
        obs, _ = env.reset(seed=None if not games else len(games))  # seeds are ignored
        start = {k: np.copy(v) for k, v in obs["observation"].items() if k != "privileged"}
        trace, done = [], False
        while not done:
            a = int(np.flatnonzero(obs["action_mask"])[0])  # the same runner play each time
            obs, r, done, _, info = env.step(a)
            trace.append((a, round(float(r), 6)))
        games.append((start, trace, info["won"]))
    for start, trace, won in games[1:]:
        assert all(np.array_equal(start[k], games[0][0][k]) for k in start)
        assert trace == games[0][1] and won == games[0][2]
    assert env.tally.games == 3 and env.tally.rate(WIN, ToySide.runner) in (0.0, 1.0)


def test_opponents_are_checked_and_can_go_to_worker_processes(tmp_path):
    with pytest.raises(ValueError, match="doesn't play chaser"):
        SingleAgentEnv(GAME, ToySide.runner, opponents(ToySide.runner, "greedy"), EnvSettings("full"))

    path = tmp_path / "runner.pt"
    Checkpoint.new(GAME, ToySide.runner, NetworkSpec.of("mlp", hidden=8), {}).save(path)
    runner = pickle.loads(pickle.dumps(opponents(ToySide.runner, str(path))))  # SubprocVectorEnv pickles opponents
    env = SingleAgentEnv(GAME, ToySide.chaser, runner, EnvSettings("full"))
    obs, _ = pickle.loads(pickle.dumps(env)).reset(seed=2)  # and the env itself, with its game
    assert obs["action_mask"].sum() > 0


def test_the_env_runs_what_the_learner_and_the_opponent_read_and_no_more():
    # the chaser observes the trail; a runner learner runs it only for an opponent that reads it
    assert toyEnv(learner(ToySide.chaser)).keepsTrail
    assert not toyEnv(learner(ToySide.runner)).keepsTrail
    assert toyEnv(learner(ToySide.runner, opponent="tracker")).keepsTrail
    reader = FixedPolicy(ToySide.chaser, 0, reads=frozenset({TRAIL}))
    assert toyEnv(SingleAgentEnv(GAME, ToySide.runner, PolicyMix([reader], [1.0]), EnvSettings("full"))).keepsTrail


def test_each_opponents_games_are_counted_apart_and_together():
    env = SingleAgentEnv(GAME, ToySide.runner, opponents(ToySide.chaser, "random", "greedy"), EnvSettings("short"))
    obs, _ = env.reset(seed=1)
    rng = np.random.default_rng(1)
    for _ in range(2000):
        obs, _, done, _, _ = env.step(rng.choice(np.flatnonzero(obs["action_mask"])))
        if done:
            obs, _ = env.reset()
        if min(tally.games for tally in env.tallies) >= 3:
            break
    random, greedy = env.tallies
    assert random.games >= 3 and greedy.games >= 3  # one opponent drawn a game, each by its weight
    assert env.tally == random + greedy


def runnerHomeInOneStep() -> int:
    """A seed whose game starts with the runner next to its home."""
    env = ToyEnv()
    for seed in range(1000):
        env.reset(seed=seed)
        if DISTANCES[env.positions[ToySide.runner]][env.home] == 1:
            return seed
    raise AssertionError("no such seed")


def test_an_episode_the_opponent_ends_before_the_learners_first_turn_is_counted_and_skipped():
    # the runner moves first: next to its home, the greedy runner steps home before
    # the chaser ever decides. The learner gets a game it can play; the lost one
    # still counts in the evaluation tallies.
    env = learner(ToySide.chaser, opponent="greedy", episode="short")
    obs, _ = env.reset(seed=runnerHomeInOneStep())
    assert not env.env.terminations[ToySide.chaser] and obs["action_mask"].any()
    assert env.tally.games == env.tally.winsOf(ToySide.runner) >= 1  # every game that ended at once counted
    env.step(int(np.flatnonzero(obs["action_mask"])[0]))  # and the game goes on


def test_a_fixed_game_that_ends_before_the_learners_first_turn_is_an_error():
    env = learner(ToySide.chaser, opponent="greedy", episode="short", fixedSeed=runnerHomeInOneStep())
    with pytest.raises(RuntimeError, match="before the learner's first decision"):
        env.reset()
