"""Which networks a player gets: the actor's kind and shape, and the critic's
(agents/networks/network_spec.py), the kinds registered by name
(agents/networks/network_registry.py)."""

import pytest

from thoth.agents.networks import NETWORKS, FlatFamily, FlatShape, NetworkSpec
from thoth.agents.networks.gnn import GraphShape
from thoth.core.representation_names import RepresentationNames
from toychase.toy_side import ToySide


def test_the_kinds_are_registered_by_name_and_an_unknown_one_is_refused():
    assert NETWORKS.kinds() == ["gat", "gnn", "mlp"]
    with pytest.raises(ValueError, match="no network 'gcn'; the registered ones are gat, gnn, mlp"):
        NetworkSpec("gcn")
    with pytest.raises(ValueError, match="a network is already registered as 'gnn'"):
        NETWORKS.register("gnn")(FlatFamily)  # a name answers to one kind


def test_a_kind_takes_its_own_shape():
    assert NetworkSpec("mlp", FlatShape(32)) == NetworkSpec.of("mlp", hidden=32)
    with pytest.raises(TypeError, match="a gat network's shape is a GraphShape"):
        NetworkSpec("gat", FlatShape())
    with pytest.raises(ValueError, match="a mlp network has no headWidth, layers: its shape is hidden"):
        NetworkSpec.of("mlp", layers=2, headWidth=64)


def test_network_shapes_default_by_kind():
    # one source of the defaults, each kind's shape: graph networks 3 layers, 64 wide; the flat network 256 wide
    assert NetworkSpec() == NetworkSpec.of("gnn", hidden=64, layers=3) == NetworkSpec("gnn", GraphShape())
    assert NetworkSpec.of("gat") == NetworkSpec.of("gat", hidden=64, layers=3)
    assert NetworkSpec.of("mlp") == NetworkSpec.of("mlp", hidden=256)
    assert NetworkSpec.of("gnn", layers=0).shape.hidden == 64 and NetworkSpec.of(hidden=8).shape.layers == 3
    assert [NetworkSpec(k).label for k in NETWORKS.kinds()] == ["gat3", "gnn3", "mlp"]
    assert NetworkSpec().shape.headWidth == 0 and NetworkSpec.of(layers=2, headWidth=64).label == "gnn2h64"
    assert NetworkSpec.of(headWidth=64).shape.headLayers == 2
    assert NetworkSpec.of(layers=2, headWidth=64, headLayers=3).label == "gnn2h64x3"
    with pytest.raises(ValueError, match="need a head width"):
        NetworkSpec.of(headLayers=3)
    with pytest.raises(ValueError, match="at least one"):
        NetworkSpec.of(headWidth=64, headLayers=0)


def test_a_network_name_says_its_whole_shape():
    shapes = [
        NetworkSpec.of(layers=2, hidden=32, headWidth=128),
        NetworkSpec.of(layers=2, hidden=64, headWidth=128, headLayers=3),
        NetworkSpec.of("gat"),
        NetworkSpec.of("mlp"),
    ]
    assert [s.name for s in shapes] == ["gnn2x32h128", "gnn2x64h128x3", "gat3x64", "mlp256"]


def test_a_critic_has_the_actors_shape_unless_it_has_its_own():
    own = NetworkSpec.of(layers=2, headWidth=64, critic=NetworkSpec.of(layers=2, hidden=32))
    assert own.name == "gnn2x64h64+gnn2x32" and own.label == "gnn2h64+gnn2"
    assert own.actor == NetworkSpec.of(layers=2, headWidth=64) and own.criticShape == NetworkSpec.of(
        layers=2, hidden=32
    )
    same = NetworkSpec.of(layers=2, headWidth=64, critic=NetworkSpec.of(layers=2, headWidth=64))
    assert same.critic is None and same == NetworkSpec.of(layers=2, headWidth=64)  # one spec, one name
    assert same.name == "gnn2x64h64" and same.criticShape == same.actor
    with pytest.raises(ValueError, match="no critic of its own"):
        NetworkSpec.of(critic=own)


def test_the_critic_is_built_to_its_own_shape():
    spec = NetworkSpec.of(layers=1, hidden=8, critic=NetworkSpec.of("mlp", hidden=16))
    actor, critic = spec.build(ToySide.runner)
    sameActor, _ = NetworkSpec.of(layers=1, hidden=8).build(ToySide.runner)
    flatCritic = NetworkSpec.of("mlp", hidden=16).build(ToySide.runner)[1]
    assert type(actor) is type(sameActor) and type(critic) is type(flatCritic)
    shapes = {name: weights.shape for name, weights in flatCritic.state_dict().items()}
    assert {name: weights.shape for name, weights in critic.state_dict().items()} == shapes


def test_a_representation_the_game_has_none_of_is_refused_when_the_networks_are_built():
    refused = "no runner actor representation 'nowhere'; the registered ones are default, moves"
    with pytest.raises(ValueError, match=refused):
        NetworkSpec.of(representations=RepresentationNames("nowhere")).build(ToySide.runner)
    with pytest.raises(ValueError, match="no runner critic representation 'nowhere'"):
        NetworkSpec.of(representations=RepresentationNames(critic="nowhere")).build(ToySide.runner)
