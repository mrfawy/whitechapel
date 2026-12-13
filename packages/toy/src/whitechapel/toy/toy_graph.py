"""Each side's observation as a graph (core.graph_spec.GraphSpec): one node per
cell, one kind of link (the board's), one move action per cell. The chaser's
critic also reads where home is (privileged)."""

from functools import cache

import numpy as np

from whitechapel.core.graph_head import GraphHead
from whitechapel.core.graph_spec import GraphSpec
from whitechapel.core.node_type import NodeType
from whitechapel.toy.toy_board import LINKS
from whitechapel.toy.toy_side import ToySide

PRIVILEGED_FIELDS = {ToySide.runner: (), ToySide.chaser: ("home",)}


@cache
def graphSpec(side: ToySide) -> GraphSpec:
    """The side's graph; the same object every time (the networks cache by it)."""
    links = np.array(LINKS, dtype=np.int64).T
    return GraphSpec((NodeType("cell", "cells"),), (links,), (GraphHead("cell", 1),), 0, PRIVILEGED_FIELDS[side])
