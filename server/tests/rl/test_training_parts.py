"""Single-agent wrapper and networks (doc/rl-review.md R6.3, B6, R1, R5)."""

import pickle

import numpy as np
import pytest

pytest.importorskip("torch")  # needs the train group: uv sync --group train

import torch

from agents import makePolicy
from agents.checkpoint import Checkpoint
from agents.networks import Critic, MaskedActor, NetworkKind, NetworkSpec, batch, flatten, inputSize
from agents.trained_policy import TrainedPolicy
from rl.encoding import PRIVILEGED
from rl.env import WhitechapelEnv
from rl.side import Side
from rl.single_agent import SingleAgentEnv
from rl.whole_game import playWholeGame
from tests.present import present


@pytest.mark.parametrize("side", [Side.jack, Side.police])
def test_learner_only_sees_its_own_turns(side):
    env = SingleAgentEnv(side, singleNight=True)
    obs, _ = env.reset(seed=1)
    rng = np.random.default_rng(1)
    for _ in range(500):
        assert env.env.agent_selection == side and obs["action_mask"].sum() > 0
        obs, reward, done, trunc, info = env.step(rng.choice(np.flatnonzero(obs["action_mask"])))
        if done:
            assert info["jack_won"] in (0.0, 1.0) and info["outcome"] > 0
            assert abs(reward) >= 0.5  # the +-1 outcome is in the last reward
            return
    pytest.fail("episode didn't end")


@pytest.mark.parametrize("side", [Side.jack, Side.police])
def test_actor_never_picks_illegal_actions(side):  # R1 safety net
    env = SingleAgentEnv(side)
    actor = MaskedActor(env.observation_space, int(env.action_space.n))
    obs, _ = env.reset(seed=2)
    for _ in range(50):
        logits, _ = actor(batch(obs))
        probs = torch.softmax(logits, dim=1)[0].detach().numpy()
        assert probs[obs["action_mask"] == 0].sum() < 1e-6
        a = torch.distributions.Categorical(logits=logits).sample().item()
        assert obs["action_mask"][a] == 1
        obs, _, done, _, _ = env.step(a)
        if done:
            obs, _ = env.reset()


def test_privileged_truth_reaches_the_police_critic_but_not_the_actor():  # R5
    env = SingleAgentEnv(Side.police)
    obs, _ = env.reset(seed=3)
    b = batch(obs)
    assert flatten(b).shape[1] == inputSize(env.observation_space)
    spots = env.env.encoding.S
    assert flatten(b, privileged=True).shape[1] == inputSize(env.observation_space) + len(PRIVILEGED) * spots
    # changing the hidden truth changes nothing for the actor
    actor = MaskedActor(env.observation_space, int(env.action_space.n))
    before, _ = actor(b)
    b["observation"]["privileged"]["jack_location"][:] = 1 - b["observation"]["privileged"]["jack_location"]
    after, _ = actor(b)
    assert torch.equal(before, after)
    assert Critic(env.observation_space)(b).shape == (1, 1)


def test_fixed_seed_replays_the_same_game():
    # the pipeline check (R6.1) needs every episode to be the same game
    env = SingleAgentEnv(Side.jack, fixedSeed=3, singleNight=True)
    games = []
    for _ in range(3):
        obs, _ = env.reset(seed=None if not games else len(games))  # seeds are ignored
        start = {k: np.copy(v) for k, v in obs["observation"].items() if k != "privileged"}
        trace, done = [], False
        while not done:
            a = int(np.flatnonzero(obs["action_mask"])[0])  # the same Jack play each time
            obs, r, done, _, info = env.step(a)
            trace.append((a, round(float(r), 6)))
        games.append((start, trace, info["outcome"]))
    for start, trace, outcome in games[1:]:
        assert all(np.array_equal(start[k], games[0][0][k]) for k in start)
        assert trace == games[0][1] and outcome == games[0][2]


def test_checkpoint_round_trip_plays_legal_moves(tmp_path):

    env = WhitechapelEnv(singleNight=True)
    path = tmp_path / "run" / "best.pt"
    Checkpoint.new(Side.jack, NetworkSpec(NetworkKind.mlp, hidden=32), {"run": "test", "win_rate": 0.5}).save(path)

    loaded = Checkpoint.load(path)
    assert loaded.side == Side.jack and loaded.meta["win_rate"] == 0.5
    jack = makePolicy(Side.jack, str(path), greedy=True)
    assert isinstance(jack, TrainedPolicy) and not jack.readsBelief
    with pytest.raises(ValueError, match="plays jack"):
        makePolicy(Side.police, str(path))
    game = playWholeGame(env, jack, makePolicy(Side.police, "random"), seed=4)  # the env refuses an illegal action
    assert game.actions and game.winner in Side


def test_the_env_draws_nothing():
    with pytest.raises(ValueError, match="draws nothing"):
        WhitechapelEnv(render_mode="human")  # a game is watched with make play
    env = WhitechapelEnv(singleNight=True)
    env.reset(seed=1)
    assert env.render_mode is None and env.render() is None
    env.close()


def test_opponents_are_checked_and_can_go_to_worker_processes(tmp_path):

    with pytest.raises(ValueError, match="reads the police belief"):
        SingleAgentEnv(Side.jack, opponent=makePolicy(Side.police, "heuristic"), policeBelief=False)
    with pytest.raises(ValueError, match="doesn't play police"):
        SingleAgentEnv(Side.jack, opponent=makePolicy(Side.jack, "evasive"))

    path = tmp_path / "jack.pt"
    Checkpoint.new(Side.jack, NetworkSpec(NetworkKind.mlp, hidden=8), {}).save(path)
    jack = pickle.loads(pickle.dumps(makePolicy(Side.jack, str(path))))  # SubprocVectorEnv pickles opponents
    obs, _ = SingleAgentEnv(Side.police, opponent=jack).reset(seed=2)
    assert obs["action_mask"].sum() > 0


def jackHomeInOneStep() -> int:
    """A seed whose night 1 has Jack's murder spot next to his hideout."""

    env = WhitechapelEnv(singleNight=True)
    for seed in range(3000):
        env.reset(seed=seed)
        tf = env.game.trackingFacade
        if env.game.graphFacade.board.spotDistances[present(tf.getJackLoc()).idx, present(tf.getJackGoal()).idx] == 1:
            return seed
    raise AssertionError("no such seed")


def test_an_episode_the_opponent_ends_before_the_learners_first_turn_is_counted_and_skipped():
    # Jack moves first: on a single night, shortest_path Jack next to his hideout
    # steps home and declares before the police ever decide. The learner gets a
    # game it can play; the lost one still counts in the evaluation tallies.

    env = SingleAgentEnv(Side.police, makePolicy(Side.jack, "shortest_path"), singleNight=True)
    obs, _ = env.reset(seed=jackHomeInOneStep())
    assert not env.env.terminations[Side.police] and obs["action_mask"].any()
    assert env.finishedEpisodes == 1 and env.jackWins == 1
    env.step(int(np.flatnonzero(obs["action_mask"])[0]))  # and the game goes on


def test_a_fixed_game_that_ends_before_the_learners_first_turn_is_an_error():

    env = SingleAgentEnv(
        Side.police, makePolicy(Side.jack, "shortest_path"), fixedSeed=jackHomeInOneStep(), singleNight=True
    )
    with pytest.raises(RuntimeError, match="before the learner's first decision"):
        env.reset()
