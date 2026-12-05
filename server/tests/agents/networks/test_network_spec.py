"""Which network a player gets: its kind and shape (agents/networks/network_spec.py)."""

from typing import Any, cast

import pytest

pytest.importorskip("torch")  # needs the train group

from agents.networks import NetworkKind, NetworkSpec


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
