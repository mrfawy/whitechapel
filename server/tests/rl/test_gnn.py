"""Graph networks (rl/gnn.py, doc/rl-review.md R3)."""

import random

import numpy as np
import pytest

torch = pytest.importorskip("torch")  # needs the train group

from rl import checkpoints
from rl.env import WhitechapelEnv
from rl.networks import batch
from rl.networks.gnn import GraphActor, GraphCritic, GraphNet, adjacency, neighbourMean
from rl.side import Side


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
    j, S = 17, env.encoding.S
    changed = {**unmasked, "observation": {**obs["observation"], "spots": obs["observation"]["spots"].copy()}}
    changed["observation"]["spots"][j] += 0.5
    after, _ = actor(batch(changed))
    moved = np.flatnonzero(~np.isclose(before[0, : 3 * S].detach(), after[0, : 3 * S].detach()))
    assert set(moved) <= {j, S + j, 2 * S + j} and len(moved) > 0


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
    from rl.networks import build

    space = env.observation_space(Side.jack)
    actor, critic = build("gnn", Side.jack, space, env.action_space(Side.jack).n, hidden=16, layers=2)
    path = tmp_path / "best.pt"
    checkpoints.save(path, Side.jack, actor, critic, net="gnn", hidden=16, layers=2, meta={"run": "t"})
    loaded, side, _ = checkpoints.loadActor(path)
    obs = observeTurn(env, Side.jack)
    assert side == Side.jack and torch.allclose(actor(batch(obs))[0], loaded(batch(obs))[0])


def test_sparse_links_compute_the_same_as_the_dense_matrices():
    S, C, A = adjacency()
    net = GraphNet(4, 4, 2, hidden=8, layers=1)
    h = torch.randn(3, S + C, 8)
    for r in range(A.shape[0]):
        sparse = getattr(net, f"A{r}")
        assert torch.allclose(neighbourMean(sparse, h), torch.einsum("nm,bmh->bnh", A[r], h), atol=1e-5)


# ---------- GATv2 attention (R3) ----------


def test_edge_lists_hold_exactly_the_links():
    from rl.networks.gnn import edges

    _, _, A = adjacency()
    for r, index in enumerate(edges()):
        src, dst = index
        assert index.shape[1] == int((A[r] > 0).sum())
        assert torch.all(A[r][dst, src] > 0)  # a link from src into dst


def test_attention_without_a_preference_is_the_mean_of_the_neighbours():
    # GATv2 with a zero attention vector weighs every neighbour the same
    from rl.networks.gnn import AttentionLayer, edges

    S, C, A = adjacency()
    layer = AttentionLayer(16, heads=4)
    h = torch.randn(3, S + C, 16)
    for r, conv in enumerate(layer.links):
        torch.nn.init.zeros_(conv.att)
        expected = neighbourMean(A[r].to_sparse(), conv.lin_l(h)) + conv.bias
        assert torch.allclose(AttentionLayer.attend(conv, h, edges()[r]), expected, atol=1e-5)


def test_a_batch_is_attended_board_by_board():
    from rl.networks.gnn import AttentionLayer, edges

    S, C, _ = adjacency()
    layer = AttentionLayer(8, heads=2)
    h = torch.randn(4, S + C, 8)
    together = AttentionLayer.attend(layer.links[1], h, edges()[1])
    alone = torch.cat([AttentionLayer.attend(layer.links[1], h[i : i + 1], edges()[1]) for i in range(4)])
    assert torch.allclose(together, alone, atol=1e-6)
    layer(h, edges()).sum().backward()
    assert all(conv.att.grad is not None for conv in layer.links)


@pytest.mark.parametrize("side", [Side.jack, Side.police])
def test_gat_networks_act_legally_and_round_trip_a_checkpoint(env, side, tmp_path):
    from rl.networks import build

    space = env.observation_space(side)
    actor, critic = build("gat", side, space, env.action_space(side).n, hidden=16, layers=2)
    obs = batch(observeTurn(env, side))
    logits, _ = actor(obs)
    mask = torch.as_tensor(obs["action_mask"]) > 0
    assert torch.all(logits[~mask] < -1e8) and critic(obs).shape == (1, 1)
    path = tmp_path / "gat.pt"
    checkpoints.save(path, side, actor, critic, net="gat", hidden=16, layers=2, meta={"run": "t"})
    loaded, loadedSide, _ = checkpoints.loadActor(path)
    assert loadedSide == side and torch.allclose(logits, loaded(obs)[0])


def test_a_network_spec_builds_its_kind_and_refuses_an_unknown_one():
    from rl.networks import NetworkSpec
    from rl.networks.gnn.attention_layer import AttentionLayer

    env = WhitechapelEnv()
    actor, _ = NetworkSpec("gat", hidden=8, layers=1).build(
        Side.jack, env.observation_space(Side.jack), env.action_space(Side.jack).n
    )
    assert any(isinstance(m, AttentionLayer) for m in actor.modules())
    with pytest.raises(ValueError, match="unknown network"):
        NetworkSpec("gcn")
