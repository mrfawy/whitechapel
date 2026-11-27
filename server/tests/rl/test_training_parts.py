"""Single-agent wrapper and networks (doc/rl-review.md R6.3, B6, R1, R5)."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")  # needs the train group: uv sync --group train

from rl.common import Side
from rl.networks import Critic, MaskedActor, flatten, inputSize
from rl.single_agent import SingleAgentEnv


def batch(obs):
    """Add a batch dimension to a (nested) observation."""
    if isinstance(obs, dict):
        return {k: batch(v) for k, v in obs.items()}
    return np.asarray(obs)[None]


@pytest.mark.parametrize("side", [Side.jack, Side.police])
def test_learner_only_sees_its_own_turns(side):
    env = SingleAgentEnv(side, single_night=True)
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
    actor = MaskedActor(env.observation_space, env.action_space.n)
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
    assert flatten(b, privileged=True).shape[1] == inputSize(env.observation_space) + 2 * 195
    # changing the hidden truth changes nothing for the actor
    actor = MaskedActor(env.observation_space, env.action_space.n)
    before, _ = actor(b)
    b["observation"]["privileged"]["jack_location"][:] = 1 - b["observation"]["privileged"]["jack_location"]
    after, _ = actor(b)
    assert torch.equal(before, after)
    assert Critic(env.observation_space)(b).shape == (1, 1)


def test_fixed_seed_replays_the_same_game():
    # the pipeline check (R6.1) needs every episode to be the same game
    env = SingleAgentEnv(Side.jack, fixedSeed=3, single_night=True)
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
