"""A side's observation as a graph (core/graph_spec.py)."""

import numpy as np
import pytest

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
