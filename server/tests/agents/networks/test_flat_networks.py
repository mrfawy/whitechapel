"""The flat networks (agents/networks: MaskedActor, Critic, flatten; doc/rl-review.md B6, R1, R5)."""

import random

import numpy as np
import pytest

pytest.importorskip("torch")  # needs the train group: uv sync --group train

import torch

from agents.networks import Critic, MaskedActor, NetworkKind, NetworkSpec, batch, flatKeys, flatten, inputSize
from tests.toy.toy import GAME
from tests.toy.toy_board import NODES
from tests.toy.toy_env import TRAIL, ToyEnv
from tests.toy.toy_side import ToySide


def observeTurn(env: ToyEnv, side: ToySide, seed: int) -> dict:
    """An observation of `side` on its own turn (random play until then; the
    next seed's game when this one ends first)."""
    env.reset(seed=seed)
    rng = random.Random(seed)
    while env.agent_selection != side and not env.terminations[env.agent_selection]:
        env.step(rng.choice(env.legalActions()))
    return env.observe(side) if not env.terminations[side] else observeTurn(env, side, seed + 1)


@pytest.mark.parametrize("side", [ToySide.runner, ToySide.chaser])
def test_actor_never_picks_illegal_actions(side):  # R1 safety net
    env = ToyEnv(trail=True)
    actor = MaskedActor(env.observation_space(side), int(env.action_space(side).n))
    rng = random.Random(2)
    obs = observeTurn(env, side, seed=2)
    for _ in range(50):
        logits, _ = actor(batch(obs))
        probs = torch.softmax(logits, dim=1)[0].detach().numpy()
        assert probs[obs["action_mask"] == 0].sum() < 1e-6
        a = torch.distributions.Categorical(logits=logits).sample().item()
        assert obs["action_mask"][a] == 1
        env.step(a)
        while not all(env.terminations.values()) and env.agent_selection != side:
            env.step(rng.choice(env.legalActions()))
        obs = observeTurn(env, side, seed=rng.randrange(1000)) if all(env.terminations.values()) else env.observe(side)


def test_privileged_truth_reaches_the_critic_but_not_the_actor():  # R5
    env = ToyEnv(trail=True)
    space = env.observation_space(ToySide.chaser)
    keys = flatKeys(space, None)
    b = batch(observeTurn(env, ToySide.chaser, seed=3))
    assert flatten(b, keys).shape[1] == inputSize(space, keys)
    assert flatten(b, keys, privileged=True).shape[1] == inputSize(space, keys) + NODES  # where home is
    # changing the hidden truth changes nothing for the actor
    actor = MaskedActor(space, int(env.action_space(ToySide.chaser).n))
    before, _ = actor(b)
    b["observation"]["privileged"]["home"][:] = 1 - b["observation"]["privileged"]["home"]
    after, _ = actor(b)
    assert torch.equal(before, after)
    assert Critic(space)(b).shape == (1, 1)


def test_without_a_graph_the_flat_networks_read_every_part_but_the_privileged_one():
    space = ToyEnv().observation_space(ToySide.chaser)
    assert flatKeys(space, None) == ("cells", "globals")
    # a graph orders the parts: its node tables, then its globals
    assert flatKeys(space, GAME.graph(ToySide.chaser)) == ("cells", "globals")
    actor, critic = NetworkSpec(NetworkKind.mlp, hidden=8).build(space, NODES, None)  # no graph needed
    obs = batch(observeTurn(ToyEnv(trail=True), ToySide.chaser, seed=4))
    logits, _ = actor(obs)
    assert logits.shape == (1, NODES) and critic(obs).shape == (1, 1)
    assert np.all(logits.detach().numpy()[obs["action_mask"] == 0] < -1e8)
    assert TRAIL in GAME.observationReads(ToySide.chaser)  # the chaser's observation needs the trail on
