"""The networks on Whitechapel's graph (env/rl/graph.py, agents/networks): the facts
its trained weights depend on."""

import random

import numpy as np
import pytest
import torch

from thoth.agents.networks import MaskedActor, batch, flatKeys, inputSize
from thoth.agents.networks.gnn import GraphActor
from thoth.agents.networks.gnn.graph_shape import GraphShape
from thoth.core.graph_spec import GraphSpec
from thoth.core.represented_side import RepresentedSide
from thoth.core.testing.present import present
from whitechapel.env.rl.actions.jack_actions import JACK_MOVE_KINDS
from whitechapel.env.rl.env import WhitechapelEnv
from whitechapel.env.rl.side import Side


def graphOf(side: Side) -> GraphSpec:
    """The side's actor graph, as its networks get it."""
    return present(RepresentedSide(side).actorGraph())


def actorOf(env, side, **shape) -> GraphActor:
    """A mean-aggregating actor of this shape (GraphShape's fields) for `side`."""
    return GraphActor(env.observation_space(side), graphOf(side), int(env.action_space(side).n), GraphShape(**shape))


@pytest.fixture(scope="module")
def env():
    return WhitechapelEnv()


def observeTurn(env, side, seed=3):
    """An observation of `side` on its own turn (random play until then)."""
    env.reset(seed=seed)
    rng = random.Random(seed)
    while env.agent_selection != side:
        env.step(rng.choice(env.legalActions()))
    return env.observe(side)


def test_per_node_head_scores_each_spot_from_its_own_features(env):
    # layers=0: changing spot j's features changes only Jack's moves to j (normal, alley, coach)
    obs = observeTurn(env, Side.jack)
    actor = actorOf(env, Side.jack, hidden=16, layers=0)
    unmasked = {**obs, "action_mask": np.ones_like(obs["action_mask"])}
    before, _ = actor(batch(unmasked))
    j, enc = 17, env.encoding
    changed = {**unmasked, "observation": {**obs["observation"], "spots": obs["observation"]["spots"].copy()}}
    changed["observation"]["spots"][j] += 0.5
    after, _ = actor(batch(changed))
    moves = slice(0, enc.jack.declare)
    moved = np.flatnonzero(~np.isclose(before[0, moves].detach(), after[0, moves].detach()))
    assert set(moved) <= {enc.jack.move(kind, j) for kind in JACK_MOVE_KINDS} and len(moved) > 0


def test_the_parts_keep_the_names_trained_weights_carry(env):
    # fast1's and every later checkpoint name their weights so: the graph spec's node
    # type names make them, and a renamed part would no longer load
    jack, police = (set(actorOf(env, side, hidden=8, layers=1).state_dict()) for side in (Side.jack, Side.police))
    for parts, names in (
        (jack, ("net.spotIn", "net.crossingIn", "spotHead", "globalHead")),
        (police, ("crossingHead", "spotHead")),
    ):
        assert all(any(key.startswith(name + ".") for key in parts) for name in names)
    assert not any(key.startswith("globalHead.") for key in police)


@pytest.mark.parametrize("side", list(Side))
def test_the_flat_networks_read_the_spots_the_crossings_then_the_globals(env, side):
    # the order of the flat networks' input vector, as their trained weights have it
    space = env.observation_space(side)
    assert flatKeys(space, graphOf(side)) == ("spots", "crossings", "globals")
    o = space["observation"]
    assert inputSize(space, flatKeys(space, graphOf(side))) == o["spots"].shape[0] * o["spots"].shape[1] + (
        o["crossings"].shape[0] * o["crossings"].shape[1] + o["globals"].shape[0]
    )


def test_the_critics_distance_fields_never_reach_the_actor():
    env = WhitechapelEnv()
    env.reset(seed=9)
    obs = batch(env.observe(Side.police))
    space = env.observation_space(Side.police)
    actor = MaskedActor(space, int(env.action_space(Side.police).n), keys=flatKeys(space, graphOf(Side.police)))
    before, _ = actor(obs)
    for field in ("jack_distance", "hideout_distance"):
        obs["observation"]["privileged"][field][:] = 1 - obs["observation"]["privileged"][field]
    after, _ = actor(obs)
    assert torch.equal(before, after)
