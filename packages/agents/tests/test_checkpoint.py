"""A trained network's file (agents/checkpoint.py), on the toy game: its keys,
and the older files that still load."""

import pytest
import torch

from thoth.agents.checkpoint import Checkpoint
from thoth.agents.networks import NetworkSpec
from thoth.core.representation_names import RepresentationNames
from toychase.toy import GAME
from toychase.toy_side import ToySide


def test_a_checkpoint_without_its_network_shape_fails_to_load(tmp_path):
    network = NetworkSpec.of("mlp", hidden=8)
    side = ToySide.runner
    actor, critic = network.build(side)
    path = tmp_path / "incomplete.pt"
    saved = {"side": "runner", "hidden": 8, "actor": actor.state_dict(), "critic": critic.state_dict(), "meta": {}}
    torch.save(saved, path)
    with pytest.raises(KeyError, match="net"):
        Checkpoint.load(path)


def test_a_checkpoint_file_keeps_its_keys(tmp_path):
    path = tmp_path / "ck.pt"
    Checkpoint.new(GAME, ToySide.chaser, NetworkSpec.of("gat", hidden=8, layers=1), {"run": "r"}).save(path)
    saved = torch.load(path)
    keys = {"side", "net", "hidden", "layers", "head", "headLayers", "representations", "actor", "critic", "meta"}
    assert set(saved) == keys and saved["representations"] == {"actor": "default", "critic": "default"}
    shape = (saved["side"], saved["net"], saved["hidden"], saved["layers"], saved["head"], saved["headLayers"])
    assert shape == ("chaser", "gat", 8, 1, 0, 2) and saved["meta"] == {"run": "r"}


def test_a_critic_of_its_own_shape_is_saved_apart_and_loads_back(tmp_path):
    path = tmp_path / "ck.pt"
    network = NetworkSpec.of("gnn", hidden=8, layers=1, critic=NetworkSpec.of("mlp", hidden=16))
    Checkpoint.new(GAME, ToySide.runner, network, {}).save(path)
    saved = torch.load(path)
    assert saved["criticNet"] == {"net": "mlp", "hidden": 16}  # each kind keeps its own shape
    loaded = Checkpoint.load(path)
    assert loaded.network == network
    loaded.networks(GAME)  # the weights fit the shapes they load into


def test_a_flat_network_saved_with_a_graph_networks_keys_loads(tmp_path):
    # flat networks saved before each kind kept its own shape have the graph keys too
    path = tmp_path / "old.pt"
    Checkpoint.new(GAME, ToySide.runner, NetworkSpec.of("mlp", hidden=8), {}).save(path)
    saved = torch.load(path)
    saved |= {"layers": 0, "head": 0, "headLayers": 2}
    torch.save(saved, path)
    old = Checkpoint.load(path)
    assert old.network == NetworkSpec.of("mlp", hidden=8)
    old.networks(GAME)


def test_the_small_heads_keep_their_weights_names_and_a_checkpoint_without_a_head_has_them(tmp_path):
    # checkpoints saved before the head width (Whitechapel's fast2) load into the same modules
    small = Checkpoint.new(GAME, ToySide.chaser, NetworkSpec.of("gnn", hidden=8, layers=1), {})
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
    wide = Checkpoint.new(GAME, ToySide.chaser, NetworkSpec.of("gnn", hidden=8, layers=1, headWidth=16), {})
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
        GAME, ToySide.runner, NetworkSpec.of("gnn", hidden=8, layers=1, headWidth=16, headLayers=3), {}
    )
    hidden = [key for key in deep.actor if key.startswith("cellHead.") and key.endswith(".weight")]
    assert len(hidden) == 4  # 3 hidden layers and the output


def test_a_network_with_auxiliary_heads_says_so_and_loads_back_with_them(tmp_path):
    path = tmp_path / "heads.pt"
    network = NetworkSpec.of("gnn", hidden=8, layers=1, auxiliary=True)
    Checkpoint.new(GAME, ToySide.chaser, network, {}).save(path)
    assert torch.load(path)["auxiliary"] is True  # a network without heads has no such key (above)
    loaded = Checkpoint.load(path)
    assert loaded.network == network and any(key.startswith("auxiliaryHeads.") for key in loaded.actor)
    actor, _ = loaded.networks(GAME)
    assert all(torch.equal(actor.state_dict()[key], value) for key, value in loaded.actor.items())


def test_a_checkpoint_without_heads_loads_into_a_network_with_them_fresh_heads_and_the_rest_as_saved():
    torch.manual_seed(0)
    plain = Checkpoint.new(GAME, ToySide.chaser, NetworkSpec.of("gnn", hidden=8, layers=1), {})
    withHeads = plain.withAuxiliary(auxiliary=True)
    assert withHeads.network == NetworkSpec.of("gnn", hidden=8, layers=1, auxiliary=True)
    actor, critic = withHeads.networks(GAME)
    weights = actor.state_dict()
    heads = {key for key in weights if key.startswith("auxiliaryHeads.")}
    assert heads and set(weights) - heads == set(plain.actor)
    assert all(torch.equal(weights[key], value) for key, value in plain.actor.items())
    assert all(torch.equal(critic.state_dict()[key], value) for key, value in plain.critic.items())


def test_a_network_without_heads_loads_a_checkpoint_with_them_by_dropping_them():
    withHeads = Checkpoint.new(GAME, ToySide.chaser, NetworkSpec.of("gnn", hidden=8, layers=1, auxiliary=True), {})
    asSaved = Checkpoint(withHeads.side, NetworkSpec.of("gnn", hidden=8, layers=1), withHeads.actor, withHeads.critic)
    actor = asSaved.player(GAME)  # a trained network plays anywhere
    assert all(torch.equal(value, withHeads.actor[key]) for key, value in actor.state_dict().items())
    plain = withHeads.withAuxiliary(auxiliary=False)
    assert not any(key.startswith("auxiliaryHeads.") for key in plain.actor)
    plain.networks(GAME)


def test_only_the_auxiliary_heads_may_be_missing_or_left_over():
    plain = Checkpoint.new(GAME, ToySide.chaser, NetworkSpec.of("gnn", hidden=8, layers=1), {})
    missing = {key: value for key, value in plain.actor.items() if key != "cellHead.weight"}
    with pytest.raises(RuntimeError, match="cellHead.weight"):
        Checkpoint(plain.side, plain.network.withAuxiliary(auxiliary=True), missing, plain.critic).networks(GAME)
    extra = {**plain.actor, "spareHead.weight": plain.actor["cellHead.weight"]}
    with pytest.raises(RuntimeError, match="spareHead.weight"):
        Checkpoint(plain.side, plain.network, extra, plain.critic).networks(GAME)


def test_a_checkpoint_saved_before_representations_reads_the_games_own(tmp_path):
    path = tmp_path / "old.pt"
    Checkpoint.new(GAME, ToySide.runner, NetworkSpec.of("mlp", hidden=8), {}).save(path)
    saved = torch.load(path)
    del saved["representations"]
    torch.save(saved, path)
    assert Checkpoint.load(path).network.representations == RepresentationNames()


def test_a_checkpoint_keeps_the_representations_its_networks_read(tmp_path):
    path = tmp_path / "moves.pt"
    network = NetworkSpec.of("mlp", hidden=8, representations=RepresentationNames("moves"))
    Checkpoint.new(GAME, ToySide.runner, network, {}).save(path)
    loaded = Checkpoint.load(path)
    assert loaded.network == network and loaded.network.name == "mlp8@moves"
    loaded.networks(GAME)  # the weights fit the networks its representations size
