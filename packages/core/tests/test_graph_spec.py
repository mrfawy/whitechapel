"""A side's observation as a graph (core/graph_spec.py)."""

import numpy as np
import pytest

from whitechapel.core.auxiliary_target import AuxiliaryTarget
from whitechapel.core.graph_head import GraphHead
from whitechapel.core.graph_spec import GraphSpec
from whitechapel.core.node_type import NodeType

NODES = (NodeType("spot", "spots"), NodeType("crossing", "crossings"))
LINKS = (np.array([[0, 1], [1, 2]]),)


def test_heads_score_node_types_the_graph_has():
    GraphSpec(NODES, LINKS, (GraphHead("crossing", 1), GraphHead("spot", 2)))
    with pytest.raises(ValueError, match="heads"):
        GraphSpec(NODES, LINKS, (GraphHead("street", 1),))
    with pytest.raises(ValueError, match="heads"):
        GraphSpec((*NODES, NodeType("spot", "more")), LINKS, ())


def test_a_relation_is_a_two_row_array_of_links():
    with pytest.raises(ValueError, match="links"):
        GraphSpec(NODES, (np.array([0, 1, 2]),), ())


def test_a_spec_is_itself_only():
    # the networks cache what they build by spec: equal contents are still two specs
    one, other = (GraphSpec(NODES, LINKS, ()) for _ in range(2))
    assert one != other and len({one, other}) == 2


def test_auxiliary_targets_are_privileged_fields_over_the_first_node_type_each_named_once():
    def spec(*targets: AuxiliaryTarget) -> GraphSpec:
        return GraphSpec(NODES, LINKS, (), privileged=("jack_location", "hideout"), auxiliary=targets)

    spot = AuxiliaryTarget("jack_spot", "jack_location", "spot", prior=0)
    assert spec(spot, AuxiliaryTarget("hideout", "hideout", "spot")).auxiliary[0] == spot
    with pytest.raises(ValueError, match="no privileged field"):
        spec(AuxiliaryTarget("jack_spot", "jack_distance", "spot"))  # the truth is a privileged field
    with pytest.raises(ValueError, match="not the node type"):
        spec(AuxiliaryTarget("jack_spot", "jack_location", "street"))  # unknown
    with pytest.raises(ValueError, match="not the node type"):
        spec(AuxiliaryTarget("jack_spot", "jack_location", "crossing"))  # the privileged fields are per spot
    with pytest.raises(ValueError, match="column"):
        spec(AuxiliaryTarget("jack_spot", "jack_location", "spot", prior=-1))
    with pytest.raises(ValueError, match="each name once"):
        spec(spot, spot)


def test_a_spec_declares_no_targets_unless_given():
    assert GraphSpec(NODES, LINKS, ()).auxiliary == ()
