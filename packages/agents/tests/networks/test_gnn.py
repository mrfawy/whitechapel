"""Graph networks (agents/networks/gnn, over a game's GraphSpec; doc/rl-review.md R3), on the toy game."""

from typing import cast

import numpy as np
import pytest
import torch
from torch_geometric.nn import GATv2Conv

from whitechapel.agents.checkpoint import Checkpoint
from whitechapel.agents.networks import NetworkSpec, batch
from whitechapel.agents.networks.gnn import (
    AttentionLayer,
    GraphActor,
    GraphCritic,
    GraphNet,
    adjacency,
    edges,
    neighbourMean,
)
from whitechapel.agents.networks.gnn.graph_shape import GraphShape
from whitechapel.core.graph_head import GraphHead
from whitechapel.core.graph_spec import GraphSpec
from whitechapel.core.population import populationOf
from whitechapel.toy.toy import GAME
from whitechapel.toy.toy_board import LINKS, NODES
from whitechapel.toy.toy_env import FEATURES, ToyEnv
from whitechapel.toy.toy_graph import graphSpec
from whitechapel.toy.toy_side import ToySide
from whitechapel.toy.turns import observeTurn


def board() -> torch.Tensor:
    """The links' averaging matrices."""
    return adjacency(graphSpec(ToySide.runner), NODES)


def boardEdges():
    return edges(graphSpec(ToySide.runner), NODES)


def actorOf(env, side, **shape) -> GraphActor:
    """A mean-aggregating actor of this shape (GraphShape's fields) for `side`."""
    return GraphActor(env.observation_space(side), graphSpec(side), int(env.action_space(side).n), GraphShape(**shape))


@pytest.fixture(scope="module")
def env():
    return ToyEnv(trail=True)  # the chaser observes the trail


@pytest.mark.parametrize("side", list(ToySide))
@pytest.mark.parametrize("layers", [0, 2])
def test_logits_cover_the_action_space_and_respect_the_mask(env, side, layers):
    obs = observeTurn(env, side)
    actor = actorOf(env, side, hidden=16, layers=layers)
    logits, _ = actor(batch(obs))
    assert logits.shape == (1, env.action_space(side).n)
    probs = torch.softmax(logits, dim=1)[0].detach().numpy()
    assert probs[obs["action_mask"] == 0].sum() < 1e-6
    for _ in range(200):
        assert obs["action_mask"][torch.multinomial(torch.from_numpy(probs), 1).item()] == 1


def test_per_node_head_scores_each_node_from_its_own_features(env):
    # layers=0: changing cell j's features changes only the action pointing at j
    obs = observeTurn(env, ToySide.runner)
    actor = actorOf(env, ToySide.runner, hidden=16, layers=0)
    unmasked = {**obs, "action_mask": np.ones_like(obs["action_mask"])}
    before, _ = actor(batch(unmasked))
    j = 5
    changed = {**unmasked, "observation": {**obs["observation"], "cells": obs["observation"]["cells"].copy()}}
    changed["observation"]["cells"][j] += 0.5
    after, _ = actor(batch(changed))
    moved = np.flatnonzero(~np.isclose(before[0].detach(), after[0].detach()))
    assert list(moved) == [j]


def test_messages_travel_only_along_links():
    A = board()
    assert A.shape == (1, NODES, NODES)
    rows = A.sum(dim=2)
    assert torch.all((rows == 0) | torch.isclose(rows, torch.ones(1)))  # averages
    assert torch.all(A.diagonal(dim1=1, dim2=2) == 0)  # own state has its own weights
    linked = {(a, b) for a, b in LINKS} | {(b, a) for a, b in LINKS}
    assert {(int(i), int(j)) for i, j in torch.nonzero(A[0])} == linked


def test_the_actor_ignores_the_truth_and_the_critic_uses_it(env):
    obs = observeTurn(env, ToySide.chaser)
    space = env.observation_space(ToySide.chaser)
    actor, critic = (
        actorOf(env, ToySide.chaser, hidden=16, layers=1),
        GraphCritic(space, graphSpec(ToySide.chaser), GraphShape(layers=1, hidden=16)),
    )
    other = {
        **obs,
        "observation": {
            **obs["observation"],
            "privileged": {k: np.roll(v, 3) for k, v in obs["observation"]["privileged"].items()},
        },
    }
    assert torch.equal(actor(batch(obs))[0], actor(batch(other))[0])
    assert not torch.equal(critic(batch(obs)), critic(batch(other)))


def test_gnn_checkpoint_round_trip(env, tmp_path):
    network = NetworkSpec.of("gnn", hidden=16, layers=2)
    side = ToySide.runner
    actor, critic = network.build(env.observation_space(side), int(env.action_space(side).n), graphSpec(side))
    path = tmp_path / "best.pt"
    Checkpoint.of(populationOf(GAME, side), network, actor, critic, {"run": "t"}).save(path)
    loaded = Checkpoint.load(path)
    obs = observeTurn(env, side)
    assert (
        loaded.population == populationOf(GAME, side).name and loaded.network == network and loaded.meta == {"run": "t"}
    )
    assert torch.allclose(actor(batch(obs))[0], loaded.player(GAME)(batch(obs))[0])


def test_sparse_links_compute_the_same_as_the_dense_matrices():
    A = board()
    net = GraphNet(graphSpec(ToySide.runner), ([FEATURES], [NODES], 2), hidden=8, layers=1)
    h = torch.randn(3, NODES, 8)
    for r in range(A.shape[0]):
        sparse = getattr(net, f"A{r}")
        assert torch.allclose(neighbourMean(sparse, h), torch.einsum("nm,bmh->bnh", A[r], h), atol=1e-5)


# ---------- GATv2 attention (R3) ----------


def test_edge_lists_hold_exactly_the_links():
    A = board()
    for r, index in enumerate(boardEdges()):
        src, dst = index
        assert index.shape[1] == int((A[r] > 0).sum())
        assert torch.all(A[r][dst, src] > 0)  # a link from src into dst


def test_attention_without_a_preference_is_the_mean_of_the_neighbours():
    # GATv2 with a zero attention vector weighs every neighbour the same
    A = board()
    layer = AttentionLayer(16, 1, heads=4)
    h = torch.randn(3, NODES, 16)
    for r, module in enumerate(layer.links):
        conv = cast(GATv2Conv, module)
        torch.nn.init.zeros_(conv.att)
        expected = neighbourMean(A[r].to_sparse(), conv.lin_l(h)) + conv.bias
        assert torch.allclose(AttentionLayer.attend(conv, h, boardEdges()[r]), expected, atol=1e-5)


def test_a_batch_is_attended_board_by_board():
    layer = AttentionLayer(8, 1, heads=2)
    h = torch.randn(4, NODES, 8)
    conv = cast(GATv2Conv, layer.links[0])
    together = AttentionLayer.attend(conv, h, boardEdges()[0])
    alone = torch.cat([AttentionLayer.attend(conv, h[i : i + 1], boardEdges()[0]) for i in range(4)])
    assert torch.allclose(together, alone, atol=1e-6)
    layer(h, boardEdges()).sum().backward()
    assert all(conv.att.grad is not None for conv in layer.links)


@pytest.mark.parametrize("side", list(ToySide))
def test_gat_networks_act_legally_and_round_trip_a_checkpoint(env, side, tmp_path):
    network = NetworkSpec.of("gat", hidden=16, layers=2)
    actor, critic = network.build(env.observation_space(side), int(env.action_space(side).n), graphSpec(side))
    obs = batch(observeTurn(env, side))
    logits, _ = actor(obs)
    mask = torch.as_tensor(obs["action_mask"]) > 0
    assert torch.all(logits[~mask] < -1e8) and critic(obs).shape == (1, 1)
    path = tmp_path / "gat.pt"
    Checkpoint.of(populationOf(GAME, side), network, actor, critic, {"run": "t"}).save(path)
    loaded = Checkpoint.load(path)
    assert loaded.population == populationOf(GAME, side).name and torch.allclose(logits, loaded.player(GAME)(obs)[0])


def test_a_network_spec_builds_its_kind(env):
    actor, _ = NetworkSpec.of("gat", hidden=8, layers=1).build(
        env.observation_space(ToySide.runner), int(env.action_space(ToySide.runner).n), graphSpec(ToySide.runner)
    )
    assert any(isinstance(m, AttentionLayer) for m in actor.modules())


@pytest.mark.parametrize(("side", "headLayers"), [(s, n) for n in (2, 3) for s in ToySide])
def test_wide_heads_act_legally_and_round_trip_a_checkpoint(env, side, headLayers, tmp_path):
    network = NetworkSpec.of("gnn", hidden=8, layers=1, headWidth=24, headLayers=headLayers)
    actor, critic = network.build(env.observation_space(side), int(env.action_space(side).n), graphSpec(side))
    obs = observeTurn(env, side)
    logits, _ = actor(batch(obs))
    legal = obs["action_mask"] > 0
    assert torch.isfinite(logits[0, legal]).all() and critic(batch(obs)).shape == (1, 1)
    path = tmp_path / "best.pt"
    Checkpoint.of(populationOf(GAME, side), network, actor, critic, {}).save(path)
    loaded = Checkpoint.load(path)
    assert loaded.network == network and torch.allclose(logits, loaded.player(GAME)(batch(obs))[0])


@pytest.mark.parametrize("side", list(ToySide))
@pytest.mark.parametrize(
    "network",
    [
        NetworkSpec.of("gnn", hidden=8, layers=0, headWidth=8),  # the sparse mean has no meta version
        NetworkSpec.of("gat", hidden=8, layers=1),
        NetworkSpec.of("mlp", hidden=8),
    ],
)
def test_a_network_makes_its_inputs_where_its_weights_are(env, side, network):
    # PyTorch's meta device stands in for a GPU: an input left on the CPU fails
    actor, critic = network.build(env.observation_space(side), int(env.action_space(side).n), graphSpec(side))
    obs = batch(observeTurn(env, side))
    logits, _ = actor.to("meta")(obs)
    assert logits.device.type == "meta" and critic.to("meta")(obs).device.type == "meta"


def test_the_parts_are_named_after_the_graphs_node_types(env):
    # trained weights carry these names (`<nodeType>In`, `<nodeType>Head`): the
    # graph spec's node type names make them, and a renamed part would no longer load
    parts = set(actorOf(env, ToySide.runner, hidden=8, layers=1).state_dict())
    assert all(any(key.startswith(name + ".") for key in parts) for name in ("net.cellIn", "cellHead"))
    assert not any(key.startswith("globalHead.") for key in parts)  # the toy game has no global actions


def test_a_graph_that_scores_another_number_of_actions_is_refused(env):
    space, actions = env.observation_space(ToySide.runner), int(env.action_space(ToySide.runner).n)
    graph = graphSpec(ToySide.runner)
    twoPerCell = GraphSpec(graph.nodeTypes, graph.relations, (GraphHead("cell", 2),))
    with pytest.raises(ValueError, match="score"):
        GraphActor(space, twoPerCell, actions)
    with pytest.raises(ValueError, match="graph"):
        NetworkSpec.of("gnn").build(space, actions, None)
