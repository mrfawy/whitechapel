"""A population learning against a frozen opponent (train/single_agent_env.py, doc/rl-review.md R6.3)."""

import pickle

import numpy as np
import pytest

from packages.train.tests.toy_learner import toyEnv
from whitechapel import agents
from whitechapel.agents.checkpoint import Checkpoint
from whitechapel.agents.networks import NetworkSpec
from whitechapel.core.metrics import WIN
from whitechapel.core.policy import Policy
from whitechapel.core.population import populationOf
from whitechapel.core.side import Side
from whitechapel.toy.fixed_policy import FixedPolicy
from whitechapel.toy.toy import CHASERS, CONNECT_FOUR, GAME, PLAYERS, RUNNERS
from whitechapel.toy.toy_board import DISTANCES
from whitechapel.toy.toy_env import TRAIL, ToyEnv
from whitechapel.toy.toy_side import ToySide
from whitechapel.train.env_settings import EnvSettings
from whitechapel.train.policy_mix import PolicyMix
from whitechapel.train.single_agent_env import SingleAgentEnv


def makePolicy(side: Side, spec: str) -> Policy:
    return agents.makePolicy(GAME, side, spec)


def learner(side: ToySide, opponent: str = "random", episode: str = "full", fixedSeed: int | None = None):
    """`side`'s population learning against the other side's `opponent`, as a training run's envs do."""
    opponents = PolicyMix.of(makePolicy, (side.opponent,), [opponent], [1])
    return SingleAgentEnv(GAME, populationOf(GAME, side), opponents, EnvSettings(episode, fixedSeed))


@pytest.mark.parametrize("side", [ToySide.runner, ToySide.chaser])
def test_learner_only_sees_its_own_turns(side):
    env = learner(side, episode="short")
    obs, _ = env.reset(seed=1)
    rng = np.random.default_rng(1)
    for _ in range(500):
        assert env.env.agent_selection == side == env.seat and obs["action_mask"].sum() > 0
        obs, reward, done, trunc, info = env.step(rng.choice(np.flatnonzero(obs["action_mask"])))
        if done:
            assert info["won"] in (0.0, 1.0) and env.tally.games == 1
            assert info["won"] == env.tally.rate(WIN)  # the info is the learner's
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
    assert env.tally.games == 3 and env.tally.rate(WIN) in (0.0, 1.0)


def test_opponents_are_checked_and_can_go_to_worker_processes(tmp_path):
    runners = PolicyMix.of(makePolicy, (ToySide.runner,), ["greedy"], [1])
    with pytest.raises(ValueError, match="not chaser"):
        SingleAgentEnv(GAME, RUNNERS, runners, EnvSettings("full")).reset(seed=0)

    path = tmp_path / "runner.pt"
    Checkpoint.new(GAME, RUNNERS, NetworkSpec.of("mlp", hidden=8), {}).save(path)
    mix = PolicyMix.of(makePolicy, (ToySide.runner,), [str(path)], [1])
    opponents = pickle.loads(pickle.dumps(mix))  # SubprocVectorEnv pickles opponents
    env = SingleAgentEnv(GAME, CHASERS, opponents, EnvSettings("full"))
    obs, _ = pickle.loads(pickle.dumps(env)).reset(seed=2)  # and the env itself, with its game
    assert obs["action_mask"].sum() > 0


def test_the_env_runs_what_the_learner_and_the_opponent_read_and_no_more():
    # the chaser observes the trail; a runner learner runs it only for an opponent that reads it
    assert toyEnv(learner(ToySide.chaser)).keepsTrail
    assert not toyEnv(learner(ToySide.runner)).keepsTrail
    assert toyEnv(learner(ToySide.runner, opponent="tracker")).keepsTrail
    reader = PolicyMix({ToySide.chaser: [FixedPolicy(ToySide.chaser, 0, reads=frozenset({TRAIL}))]}, [1])
    assert toyEnv(SingleAgentEnv(GAME, RUNNERS, reader, EnvSettings("full"))).keepsTrail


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
    assert env.tally.games >= 1 and env.tally.points == 0  # the learner lost each one
    env.step(int(np.flatnonzero(obs["action_mask"])[0]))  # and the game goes on


def test_a_fixed_game_that_ends_before_the_learners_first_turn_is_an_error():
    env = learner(ToySide.chaser, opponent="greedy", episode="short", fixedSeed=runnerHomeInOneStep())
    with pytest.raises(RuntimeError, match="before the learner's first decision"):
        env.reset()


def test_a_symmetric_populations_learner_plays_the_seats_in_turn_against_an_opponent_in_the_other():
    opponents = PolicyMix.of(
        lambda seat, spec: agents.makePolicy(CONNECT_FOUR, seat, spec), PLAYERS.seats, ["random"], [1]
    )
    env = SingleAgentEnv(CONNECT_FOUR, PLAYERS, opponents, EnvSettings("game"))
    rng, seats = np.random.default_rng(0), []
    for game in range(4):
        obs, _ = env.reset(seed=game)
        seats.append(env.seat)
        assert env.env.agent_selection == env.seat and env.opponent is not None
        assert env.opponent.side == env.seat.opponent
        done = False
        while not done:
            obs, _, done, _, _ = env.step(rng.choice(np.flatnonzero(obs["action_mask"])))
    assert seats == [*PLAYERS.seats, *PLAYERS.seats] and env.tally.games == 4
