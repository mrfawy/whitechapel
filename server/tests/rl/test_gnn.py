"""Graph networks (rl/gnn.py, doc/rl-review.md R3)."""

import random
from typing import Any, cast

import numpy as np
import pytest

pytest.importorskip("torch")  # needs the train group

import torch
from torch_geometric.nn import GATv2Conv

from agents.checkpoint import Checkpoint
from agents.networks import NetworkKind, NetworkSpec, batch
from agents.networks.gnn import AttentionLayer, GraphActor, GraphCritic, GraphNet, adjacency, edges, neighbourMean
from rl.encoding import JACK_MOVE_KINDS
from rl.env import WhitechapelEnv
from rl.side import Side
from tests.rl.whitechapel import GAME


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


@pytest.mark.parametrize("side", [Side.jack, Side.police])
@pytest.mark.parametrize("layers", [0, 2])
def test_logits_cover_the_action_space_and_respect_the_mask(env, side, layers):
    obs = observeTurn(env, side)
    actor = GraphActor(env.observation_space(side), side, hidden=16, layers=layers)
    logits, _ = actor(batch(obs))
    assert logits.shape == (1, env.action_space(side).n)
    probs = torch.softmax(logits, dim=1)[0].detach().numpy()
    assert probs[obs["action_mask"] == 0].sum() < 1e-6
    for _ in range(200):
        assert obs["action_mask"][torch.multinomial(torch.from_numpy(probs), 1).item()] == 1


def test_per_node_head_scores_each_spot_from_its_own_features(env):
    # layers=0: changing spot j's features changes only the actions pointing at j
    obs = observeTurn(env, Side.jack)
    actor = GraphActor(env.observation_space(Side.jack), Side.jack, hidden=16, layers=0)
    unmasked = {**obs, "action_mask": np.ones_like(obs["action_mask"])}
    before, _ = actor(batch(unmasked))
    j, enc = 17, env.encoding
    changed = {**unmasked, "observation": {**obs["observation"], "spots": obs["observation"]["spots"].copy()}}
    changed["observation"]["spots"][j] += 0.5
    after, _ = actor(batch(changed))
    moves = slice(0, enc.DECLARE)
    moved = np.flatnonzero(~np.isclose(before[0, moves].detach(), after[0, moves].detach()))
    assert set(moved) <= {enc.jackMove(kind, j) for kind in JACK_MOVE_KINDS} and len(moved) > 0


def test_messages_travel_only_along_links():
    S, C, A = adjacency()
    assert A.shape == (3, S + C, S + C)
    rows = A.sum(dim=2)
    assert torch.all((rows == 0) | torch.isclose(rows, torch.ones(1)))  # averages
    assert torch.all(A.diagonal(dim1=1, dim2=2) == 0)  # own state has its own weights
    assert A[1, :S, S:].sum() == 0 and A[2, :S].sum() == 0  # jack: spots only; police: crossings only


def test_police_actor_ignores_the_truth_and_critic_uses_it(env):
    obs = observeTurn(env, Side.police)
    space = env.observation_space(Side.police)
    actor, critic = GraphActor(space, Side.police, hidden=16, layers=1), GraphCritic(space, hidden=16, layers=1)
    other = {
        **obs,
        "observation": {
            **obs["observation"],
            "privileged": {k: np.roll(v, 5) for k, v in obs["observation"]["privileged"].items()},
        },
    }
    assert torch.equal(actor(batch(obs))[0], actor(batch(other))[0])
    assert not torch.equal(critic(batch(obs)), critic(batch(other)))


def test_gnn_checkpoint_round_trip(env, tmp_path):
    network = NetworkSpec(NetworkKind.gnn, hidden=16, layers=2)
    actor, critic = network.build(Side.jack, env.observation_space(Side.jack), int(env.action_space(Side.jack).n))
    path = tmp_path / "best.pt"
    Checkpoint.of(Side.jack, network, actor, critic, {"run": "t"}).save(path)
    loaded = Checkpoint.load(path)
    obs = observeTurn(env, Side.jack)
    assert loaded.side == Side.jack and loaded.network == network and loaded.meta == {"run": "t"}
    assert torch.allclose(actor(batch(obs))[0], loaded.player(GAME)(batch(obs))[0])


def test_sparse_links_compute_the_same_as_the_dense_matrices():
    S, C, A = adjacency()
    net = GraphNet(4, 4, 2, hidden=8, layers=1)
    h = torch.randn(3, S + C, 8)
    for r in range(A.shape[0]):
        sparse = getattr(net, f"A{r}")
        assert torch.allclose(neighbourMean(sparse, h), torch.einsum("nm,bmh->bnh", A[r], h), atol=1e-5)


# ---------- GATv2 attention (R3) ----------


def test_edge_lists_hold_exactly_the_links():
    _, _, A = adjacency()
    for r, index in enumerate(edges()):
        src, dst = index
        assert index.shape[1] == int((A[r] > 0).sum())
        assert torch.all(A[r][dst, src] > 0)  # a link from src into dst


def test_attention_without_a_preference_is_the_mean_of_the_neighbours():
    # GATv2 with a zero attention vector weighs every neighbour the same
    S, C, A = adjacency()
    layer = AttentionLayer(16, heads=4)
    h = torch.randn(3, S + C, 16)
    for r, module in enumerate(layer.links):
        conv = cast(GATv2Conv, module)
        torch.nn.init.zeros_(conv.att)
        expected = neighbourMean(A[r].to_sparse(), conv.lin_l(h)) + conv.bias
        assert torch.allclose(AttentionLayer.attend(conv, h, edges()[r]), expected, atol=1e-5)


def test_a_batch_is_attended_board_by_board():
    S, C, _ = adjacency()
    layer = AttentionLayer(8, heads=2)
    h = torch.randn(4, S + C, 8)
    conv = cast(GATv2Conv, layer.links[1])
    together = AttentionLayer.attend(conv, h, edges()[1])
    alone = torch.cat([AttentionLayer.attend(conv, h[i : i + 1], edges()[1]) for i in range(4)])
    assert torch.allclose(together, alone, atol=1e-6)
    layer(h, edges()).sum().backward()
    assert all(conv.att.grad is not None for conv in layer.links)


@pytest.mark.parametrize("side", [Side.jack, Side.police])
def test_gat_networks_act_legally_and_round_trip_a_checkpoint(env, side, tmp_path):
    network = NetworkSpec(NetworkKind.gat, hidden=16, layers=2)
    actor, critic = network.build(side, env.observation_space(side), int(env.action_space(side).n))
    obs = batch(observeTurn(env, side))
    logits, _ = actor(obs)
    mask = torch.as_tensor(obs["action_mask"]) > 0
    assert torch.all(logits[~mask] < -1e8) and critic(obs).shape == (1, 1)
    path = tmp_path / "gat.pt"
    Checkpoint.of(side, network, actor, critic, {"run": "t"}).save(path)
    loaded = Checkpoint.load(path)
    assert loaded.side == side and torch.allclose(logits, loaded.player(GAME)(obs)[0])


def test_a_network_spec_builds_its_kind_and_refuses_an_unknown_one():
    env = WhitechapelEnv()
    actor, _ = NetworkSpec(NetworkKind.gat, hidden=8, layers=1).build(
        Side.jack, env.observation_space(Side.jack), int(env.action_space(Side.jack).n)
    )
    assert any(isinstance(m, AttentionLayer) for m in actor.modules())
    with pytest.raises(ValueError, match="not a valid NetworkKind"):
        NetworkKind("gcn")
    with pytest.raises(TypeError, match="NetworkKind"):
        NetworkSpec(cast(Any, "gat"))  # a str, not a NetworkKind, on purpose


def test_network_shapes_default_by_kind():
    # one source of the defaults: graph networks 3 layers, 64 wide; the flat network 256 wide
    assert NetworkSpec() == NetworkSpec(NetworkKind.gnn, hidden=64, layers=3)
    assert NetworkSpec(NetworkKind.gat) == NetworkSpec(NetworkKind.gat, hidden=64, layers=3)
    assert NetworkSpec(NetworkKind.mlp) == NetworkSpec(NetworkKind.mlp, hidden=256, layers=0)
    assert NetworkSpec(NetworkKind.gnn, layers=0).hidden == 64 and NetworkSpec(hidden=8).layers == 3
    assert [NetworkSpec(k).label for k in NetworkKind] == ["mlp", "gnn3", "gat3"]
    assert NetworkSpec().headWidth == 0 and NetworkSpec(layers=2, headWidth=64).label == "gnn2h64"
    assert NetworkSpec(headWidth=64).headLayers == 2
    assert NetworkSpec(layers=2, headWidth=64, headLayers=3).label == "gnn2h64x3"
    with pytest.raises(ValueError, match="no heads"):
        NetworkSpec(NetworkKind.mlp, headWidth=64)
    with pytest.raises(ValueError, match="need a head width"):
        NetworkSpec(headLayers=3)
    with pytest.raises(ValueError, match="at least one"):
        NetworkSpec(headWidth=64, headLayers=0)


def test_a_network_name_says_its_whole_shape():
    shapes = [
        NetworkSpec(layers=2, hidden=32, headWidth=128),
        NetworkSpec(layers=2, hidden=64, headWidth=128, headLayers=3),
        NetworkSpec(NetworkKind.gat),
        NetworkSpec(NetworkKind.mlp),
    ]
    assert [s.name for s in shapes] == ["gnn2x32h128", "gnn2x64h128x3", "gat3x64", "mlp256"]


def test_a_checkpoint_without_its_network_shape_fails_to_load(env, tmp_path):
    network = NetworkSpec(NetworkKind.mlp, hidden=8)
    actor, critic = network.build(Side.jack, env.observation_space(Side.jack), int(env.action_space(Side.jack).n))
    path = tmp_path / "incomplete.pt"
    saved = {"side": "jack", "hidden": 8, "actor": actor.state_dict(), "critic": critic.state_dict(), "meta": {}}
    torch.save(saved, path)
    with pytest.raises(KeyError, match="net"):
        Checkpoint.load(path)


def test_a_checkpoint_file_keeps_its_keys(env, tmp_path):
    path = tmp_path / "ck.pt"
    Checkpoint.new(GAME, Side.police, NetworkSpec(NetworkKind.gat, hidden=8, layers=1), {"run": "r"}).save(path)
    saved = torch.load(path)
    assert set(saved) == {"side", "net", "hidden", "layers", "head", "headLayers", "actor", "critic", "meta"}
    shape = (saved["side"], saved["net"], saved["hidden"], saved["layers"], saved["head"], saved["headLayers"])
    assert shape == ("police", "gat", 8, 1, 0, 2) and saved["meta"] == {"run": "r"}


@pytest.mark.parametrize(("side", "headLayers"), [(Side.jack, 2), (Side.police, 2), (Side.jack, 3), (Side.police, 3)])
def test_wide_heads_act_legally_and_round_trip_a_checkpoint(env, side, headLayers, tmp_path):
    network = NetworkSpec(NetworkKind.gnn, hidden=8, layers=1, headWidth=24, headLayers=headLayers)
    actor, critic = network.build(side, env.observation_space(side), int(env.action_space(side).n))
    obs = observeTurn(env, side)
    logits, _ = actor(batch(obs))
    legal = obs["action_mask"] > 0
    assert torch.isfinite(logits[0, legal]).all() and critic(batch(obs)).shape == (1, 1)
    path = tmp_path / "best.pt"
    Checkpoint.of(side, network, actor, critic, {}).save(path)
    loaded = Checkpoint.load(path)
    assert loaded.network == network and torch.allclose(logits, loaded.player(GAME)(batch(obs))[0])


def test_the_small_heads_keep_their_weights_names_and_a_checkpoint_without_a_head_has_them(tmp_path):
    # fast2's checkpoints, saved before the head width, load into the same modules
    small = Checkpoint.new(GAME, Side.police, NetworkSpec(NetworkKind.gnn, hidden=8, layers=1), {})
    assert {"crossingHead.weight", "spotHead.weight"} <= set(small.actor) and "value.0.weight" in small.critic
    path = tmp_path / "old.pt"
    small.save(path)
    saved = torch.load(path)
    del saved["head"], saved["headLayers"]
    torch.save(saved, path)
    old = Checkpoint.load(path)
    assert old.network.headWidth == 0
    old.networks(GAME)  # the saved weights fit the small heads


def test_a_checkpoint_with_wide_heads_and_no_head_layers_has_two(tmp_path):
    # the police size experiment's checkpoints, saved before the head layers
    wide = Checkpoint.new(GAME, Side.police, NetworkSpec(NetworkKind.gnn, hidden=8, layers=1, headWidth=16), {})
    assert {"spotHead.4.weight", "value.4.weight"} <= {*wide.actor, *wide.critic}  # 2 hidden layers, then the output
    path = tmp_path / "old.pt"
    wide.save(path)
    saved = torch.load(path)
    del saved["headLayers"]
    torch.save(saved, path)
    old = Checkpoint.load(path)
    assert old.network == NetworkSpec(NetworkKind.gnn, hidden=8, layers=1, headWidth=16, headLayers=2)
    old.networks(GAME)


def test_a_head_has_as_many_hidden_layers_as_it_says():
    deep = Checkpoint.new(
        GAME, Side.jack, NetworkSpec(NetworkKind.gnn, hidden=8, layers=1, headWidth=16, headLayers=3), {}
    )
    hidden = [key for key in deep.actor if key.startswith("spotHead.") and key.endswith(".weight")]
    assert len(hidden) == 4  # 3 hidden layers and the output


@pytest.mark.parametrize("side", [Side.jack, Side.police])
@pytest.mark.parametrize(
    "network",
    [
        NetworkSpec(NetworkKind.gnn, hidden=8, layers=0, headWidth=8),  # the sparse mean has no meta version
        NetworkSpec(NetworkKind.gat, hidden=8, layers=1),
        NetworkSpec(NetworkKind.mlp, hidden=8),
    ],
)
def test_a_network_makes_its_inputs_where_its_weights_are(env, side, network):
    # PyTorch's meta device stands in for a GPU: an input left on the CPU fails
    actor, critic = network.build(side, env.observation_space(side), int(env.action_space(side).n))
    obs = batch(observeTurn(env, side))
    logits, _ = actor.to("meta")(obs)
    assert logits.device.type == "meta" and critic.to("meta")(obs).device.type == "meta"
