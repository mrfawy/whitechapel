"""A trained network's file (agents/checkpoint.py), on the toy game: its keys,
and the older files that still load."""

import pytest
import torch

from whitechapel import agents
from whitechapel.agents.checkpoint import Checkpoint
from whitechapel.agents.networks import NetworkSpec
from whitechapel.toy.toy import CHASERS, CONNECT_FOUR, GAME, PLAYERS, RUNNERS
from whitechapel.toy.toy_env import ToyEnv
from whitechapel.toy.toy_graph import graphSpec
from whitechapel.toy.toy_side import ToySide


def test_a_checkpoint_without_its_network_shape_fails_to_load(tmp_path):
    env = ToyEnv()
    network = NetworkSpec.of("mlp", hidden=8)
    side = ToySide.runner
    actor, critic = network.build(env.observation_space(side), int(env.action_space(side).n), graphSpec(side))
    path = tmp_path / "incomplete.pt"
    saved = {"side": "runner", "hidden": 8, "actor": actor.state_dict(), "critic": critic.state_dict(), "meta": {}}
    torch.save(saved, path)
    with pytest.raises(KeyError, match="net"):
        Checkpoint.load(path)


def test_a_checkpoint_file_keeps_its_keys(tmp_path):
    path = tmp_path / "ck.pt"
    Checkpoint.new(GAME, CHASERS, NetworkSpec.of("gat", hidden=8, layers=1), {"run": "r"}).save(path)
    saved = torch.load(path)
    assert set(saved) == {"population", "net", "hidden", "layers", "head", "headLayers", "actor", "critic", "meta"}
    shape = (saved["population"], saved["net"], saved["hidden"], saved["layers"], saved["head"], saved["headLayers"])
    assert shape == ("player.chaser", "gat", 8, 1, 0, 2) and saved["meta"] == {"run": "r"}


def test_a_critic_of_its_own_shape_is_saved_apart_and_loads_back(tmp_path):
    path = tmp_path / "ck.pt"
    network = NetworkSpec.of("gnn", hidden=8, layers=1, critic=NetworkSpec.of("mlp", hidden=16))
    Checkpoint.new(GAME, RUNNERS, network, {}).save(path)
    saved = torch.load(path)
    assert saved["criticNet"] == {"net": "mlp", "hidden": 16}  # each kind keeps its own shape
    loaded = Checkpoint.load(path)
    assert loaded.network == network
    loaded.networks(GAME)  # the weights fit the shapes they load into


def test_a_flat_network_saved_with_a_graph_networks_keys_loads(tmp_path):
    # flat networks saved before each kind kept its own shape have the graph keys too
    path = tmp_path / "old.pt"
    Checkpoint.new(GAME, RUNNERS, NetworkSpec.of("mlp", hidden=8), {}).save(path)
    saved = torch.load(path)
    saved |= {"layers": 0, "head": 0, "headLayers": 2}
    torch.save(saved, path)
    old = Checkpoint.load(path)
    assert old.network == NetworkSpec.of("mlp", hidden=8)
    old.networks(GAME)


def test_the_small_heads_keep_their_weights_names_and_a_checkpoint_without_a_head_has_them(tmp_path):
    # checkpoints saved before the head width (Whitechapel's fast2) load into the same modules
    small = Checkpoint.new(GAME, CHASERS, NetworkSpec.of("gnn", hidden=8, layers=1), {})
    assert "cellHead.weight" in small.actor and "value.0.weight" in small.critic
    path = tmp_path / "old.pt"
    small.save(path)
    saved = torch.load(path)
    del saved["head"], saved["headLayers"]
    torch.save(saved, path)
    old = Checkpoint.load(path)
    assert old.network.shape.headWidth == 0
    old.networks(GAME)  # the saved weights fit the small heads


def test_a_checkpoint_with_wide_heads_and_no_head_layers_has_two(tmp_path):
    # checkpoints saved before the head layers (Whitechapel's police size experiment)
    wide = Checkpoint.new(GAME, CHASERS, NetworkSpec.of("gnn", hidden=8, layers=1, headWidth=16), {})
    assert {"cellHead.4.weight", "value.4.weight"} <= {*wide.actor, *wide.critic}  # 2 hidden layers, then the output
    path = tmp_path / "old.pt"
    wide.save(path)
    saved = torch.load(path)
    del saved["headLayers"]
    torch.save(saved, path)
    old = Checkpoint.load(path)
    assert old.network == NetworkSpec.of("gnn", hidden=8, layers=1, headWidth=16, headLayers=2)
    old.networks(GAME)


def test_a_head_has_as_many_hidden_layers_as_it_says():
    deep = Checkpoint.new(
        GAME, RUNNERS, NetworkSpec.of("gnn", hidden=8, layers=1, headWidth=16, headLayers=3), {}
    )
    hidden = [key for key in deep.actor if key.startswith("cellHead.") and key.endswith(".weight")]
    assert len(hidden) == 4  # 3 hidden layers and the output


def test_a_file_saved_before_populations_names_its_side_and_loads_as_that_sides_population(tmp_path):
    path = tmp_path / "old.pt"
    Checkpoint.new(GAME, CHASERS, NetworkSpec.of("mlp", hidden=8), {}).save(path)
    saved = torch.load(path)
    saved["side"] = saved.pop("population").removeprefix("player.")
    torch.save(saved, path)
    assert Checkpoint.load(path).population == "player.chaser"


def test_a_symmetric_games_checkpoint_plays_either_seat(tmp_path):
    path = tmp_path / "players.pt"
    Checkpoint.new(CONNECT_FOUR, PLAYERS, NetworkSpec.of("gnn", hidden=8, layers=1), {}).save(path)
    for seat in CONNECT_FOUR.sides:
        assert agents.makePolicy(CONNECT_FOUR, seat, str(path)).side == seat
