"""Which networks a player gets: the actor's kind and shape, and the critic's
(agents/networks/network_spec.py)."""

from typing import Any, cast

import pytest

from whitechapel.agents.networks import NetworkKind, NetworkSpec
from whitechapel.toy.toy_env import ToyEnv
from whitechapel.toy.toy_graph import graphSpec
from whitechapel.toy.toy_side import ToySide


def test_an_unknown_network_kind_is_refused():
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


def test_a_critic_has_the_actors_shape_unless_it_has_its_own():
    own = NetworkSpec(layers=2, headWidth=64, critic=NetworkSpec(layers=2, hidden=32))
    assert own.name == "gnn2x64h64+gnn2x32" and own.label == "gnn2h64+gnn2"
    assert own.actor == NetworkSpec(layers=2, headWidth=64) and own.criticShape == NetworkSpec(layers=2, hidden=32)
    same = NetworkSpec(layers=2, headWidth=64, critic=NetworkSpec(layers=2, headWidth=64))
    assert same.critic is None and same == NetworkSpec(layers=2, headWidth=64)  # one spec, one name
    assert same.name == "gnn2x64h64" and same.criticShape == same.actor
    with pytest.raises(ValueError, match="no critic of its own"):
        NetworkSpec(critic=own)


def test_the_critic_is_built_to_its_own_shape():
    space = ToyEnv().observation_space(ToySide.runner)
    actions = int(ToyEnv().action_space(ToySide.runner).n)
    spec = NetworkSpec(layers=1, hidden=8, critic=NetworkSpec(NetworkKind.mlp, hidden=16))
    actor, critic = spec.build(space, actions, graphSpec(ToySide.runner))
    sameActor, _ = NetworkSpec(layers=1, hidden=8).build(space, actions, graphSpec(ToySide.runner))
    flatCritic = NetworkSpec(NetworkKind.mlp, hidden=16).build(space, actions, graphSpec(ToySide.runner))[1]
    assert type(actor) is type(sameActor) and type(critic) is type(flatCritic)
    shapes = {name: weights.shape for name, weights in flatCritic.state_dict().items()}
    assert {name: weights.shape for name, weights in critic.state_dict().items()} == shapes
