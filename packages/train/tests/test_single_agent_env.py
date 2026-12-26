"""One side learning against frozen opponents (train/single_agent_env.py)."""

import pickle
from collections import Counter

import numpy as np
import pytest

from packages.train.tests.toy_learner import toyEnv
from thoth.agents.checkpoint import Checkpoint
from thoth.agents.networks import NetworkSpec
from thoth.core.observation_keys import CRITIC, EPISODE_END, OBSERVATION
from thoth.core.representation_names import RepresentationNames
from thoth.train.env_settings import EnvSettings
from thoth.train.envs import trainingEnvs
from thoth.train.policy_mix import PolicyMix
from thoth.train.single_agent_env import SingleAgentEnv
from thoth.train.train_config import TrainConfig
from thoth.train.weighted_opponent import WeightedOpponent
from toychase.fixed_policy import FixedPolicy
from toychase.tictactoe_side import TicTacToeSide
from toychase.toy import GAME, TICTACTOE
from toychase.toy_board import DISTANCES
from toychase.toy_env import TRAIL, ToyEnv
from toychase.toy_side import ToySide

CROSS, NOUGHT = TicTacToeSide.cross, TicTacToeSide.nought


def opponents(side: ToySide, *specs: str) -> PolicyMix:
    """`side`'s policies of these specs, an even mix, as a training run makes them."""
    return PolicyMix.of(GAME, side, [WeightedOpponent(spec) for spec in specs])


def learner(side: ToySide, opponent: str = "random", episode: str = "full", fixedSeed: int | None = None):
    """`side` learning against the other side's `opponent`, as a training run's envs do."""
    return SingleAgentEnv(GAME, side, [opponents(side.opponent, opponent)], EnvSettings(episode, fixedSeed))


@pytest.mark.parametrize("side", [ToySide.runner, ToySide.chaser])
def test_learner_only_sees_its_own_turns(side):
    env = learner(side, episode="short")
    obs, _ = env.reset(seed=1)
    rng = np.random.default_rng(1)
    for _ in range(500):
        assert env.env.agent_selection == side and obs["action_mask"].sum() > 0
        obs, reward, done, trunc, info = env.step(rng.choice(np.flatnonzero(obs["action_mask"])))
        if done:
            assert info["won"] == float(env.env.infos[side][EPISODE_END].winner == side)  # the info is the learner's
            assert abs(reward) >= 0.5  # the +-1 outcome is in the last reward
            return
        assert info == {"won": 0.0}  # the same keys on every step
    pytest.fail("episode didn't end")


def test_fixed_seed_replays_the_same_game():
    # the pipeline check needs every episode to be the same game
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


def test_opponents_are_checked_and_can_go_to_worker_processes(tmp_path):
    with pytest.raises(ValueError, match="doesn't play chaser"):
        SingleAgentEnv(GAME, ToySide.runner, [opponents(ToySide.runner, "greedy")], EnvSettings("full"))

    path = tmp_path / "runner.pt"
    Checkpoint.new(GAME, ToySide.runner, NetworkSpec.of("mlp", hidden=8), {}).save(path)
    runner = pickle.loads(pickle.dumps(opponents(ToySide.runner, str(path))))  # SubprocVectorEnv pickles opponents
    env = SingleAgentEnv(GAME, ToySide.chaser, [runner], EnvSettings("full"))
    obs, _ = pickle.loads(pickle.dumps(env)).reset(seed=2)  # and the env itself, with its game
    assert obs["action_mask"].sum() > 0


def test_the_learner_gets_its_critics_own_parts_apart_from_its_actors_observation():
    obs, _ = learner(ToySide.chaser).reset(seed=1)
    assert set(obs[OBSERVATION]) == {"cells", "globals"} and set(obs[CRITIC]) == {"privileged"}
    obs, _ = learner(ToySide.runner).reset(seed=1)
    assert CRITIC not in obs  # the runner's critic reads its actor's observation alone


def test_a_learner_of_another_representation_plays_its_choices_as_the_games_moves():
    settings = EnvSettings("short", representations=RepresentationNames("moves"))
    env = SingleAgentEnv(GAME, ToySide.runner, [opponents(ToySide.chaser, "random")], settings)
    obs, _ = env.reset(seed=1)
    assert set(obs[OBSERVATION]) == {"moves", "globals"} and env.action_space.n == len(obs["action_mask"])
    here = toyEnv(env).positions[ToySide.runner]
    env.step(0)  # its first choice: staying where it stands
    assert toyEnv(env).positions[ToySide.runner] == here


def test_the_env_runs_what_the_learner_and_the_opponent_read_and_no_more():
    # the chaser observes the trail; a runner learner runs it only for an opponent that reads it
    assert toyEnv(learner(ToySide.chaser)).keepsTrail
    assert not toyEnv(learner(ToySide.runner)).keepsTrail
    assert toyEnv(learner(ToySide.runner, opponent="tracker")).keepsTrail
    reader = FixedPolicy(ToySide.chaser, 0, reads=frozenset({TRAIL}))
    assert toyEnv(SingleAgentEnv(GAME, ToySide.runner, [PolicyMix([reader], [1.0])], EnvSettings("full"))).keepsTrail


def test_each_game_draws_one_opponent_of_the_mix():
    env = SingleAgentEnv(GAME, ToySide.runner, [opponents(ToySide.chaser, "random", "greedy")], EnvSettings("short"))
    drawn = [0, 0]
    for game in range(20):
        env.reset(seed=game)
        drawn[env.opponent.drawn] += 1
    assert min(drawn) >= 3 and sum(drawn) == 20  # one opponent a game, each by its weight


def played(env: SingleAgentEnv, seed: int | None) -> tuple[int, list[tuple[int, float]]]:
    """A game after a reset with `seed` (None: the env's next), the learner taking its first legal move each
    turn: the game's seed, and each move with the reward after it."""
    obs, _ = env.reset(seed=seed)
    seen, done = [], False
    while not done:
        action = int(np.flatnonzero(obs["action_mask"])[0])
        obs, reward, done, _, _ = env.step(action)
        seen.append((action, round(float(reward), 6)))
    return env.env.gameSeed(), seen


def test_a_training_game_depends_only_on_its_seed_and_the_learners_moves():
    # the opponent draws from the game's own stream, not from one the games before it advanced
    env = learner(ToySide.runner, opponent="random", episode="full")
    played(env, 1)
    seed, later = played(env, None)  # the env's next game
    assert played(learner(ToySide.runner, opponent="random", episode="full"), seed) == (seed, later)


def runnerHomeInOneStep() -> int:
    """A seed whose game starts with the runner next to its home."""
    env = ToyEnv()
    for seed in range(1000):
        env.reset(seed=seed)
        if DISTANCES[env.positions[ToySide.runner]][env.home] == 1:
            return seed
    raise AssertionError("no such seed")


def test_an_episode_the_opponent_ends_before_the_learners_first_turn_is_skipped():
    # the runner moves first: next to its home, the greedy runner steps home before
    # the chaser ever decides. The learner gets another game, one it can play.
    env = learner(ToySide.chaser, opponent="greedy", episode="short")
    seed = runnerHomeInOneStep()
    obs, _ = env.reset(seed=seed)
    assert not env.env.terminations[ToySide.chaser] and obs["action_mask"].any() and env.env.gameSeed() != seed
    env.step(int(np.flatnonzero(obs["action_mask"])[0]))  # and the game goes on


def test_a_fixed_game_that_ends_before_the_learners_first_turn_is_an_error():
    env = learner(ToySide.chaser, opponent="greedy", episode="short", fixedSeed=runnerHomeInOneStep())
    with pytest.raises(RuntimeError, match="before the learner's first decision"):
        env.reset()


def test_in_a_symmetric_game_the_learner_takes_either_seat_drawn_evenly_from_each_games_seed():
    env = trainingEnvs(TICTACTOE, TrainConfig(side=CROSS, seed=0), "game", NetworkSpec())()
    assert {seat: mix.side for seat, mix in env.opponents.items()} == {CROSS: NOUGHT, NOUGHT: CROSS}
    seats = Counter()
    for game in range(100):
        env.reset(seed=game)
        assert env.env.agent_selection == env.seat and env.opponent.side == env.seat.opponent
        seats[env.seat] += 1
    assert 35 <= seats[CROSS] <= 65 and seats[CROSS] + seats[NOUGHT] == 100


def test_in_a_symmetric_game_the_learner_is_paid_from_its_seat():
    env = trainingEnvs(TICTACTOE, TrainConfig(side=CROSS, seed=0), "game", NetworkSpec())()
    finished = set()
    for game in range(40):
        obs, _ = env.reset(seed=game)
        done, reward, info = False, 0.0, {}
        while not done:
            obs, reward, done, _, info = env.step(int(np.flatnonzero(obs["action_mask"])[0]))
        end = env.env.infos[env.seat][EPISODE_END]
        assert reward == end.outcomeSign(env.seat)  # the outcome of the seat it played, 0 for a draw
        assert info["won"] == float(end.winner == env.seat)
        finished.add(env.seat)
    assert finished == {CROSS, NOUGHT}
