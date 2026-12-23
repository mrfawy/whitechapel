"""Each side's observation as a graph (core.graph_spec.GraphSpec): one node per
cell, one kind of link (the board's), one move action per cell. The chaser's
critic also reads where home is (privileged), and the chaser's network may
learn, in training, to predict it (an auxiliary target, with no prior)."""

from functools import cache

import numpy as np

from whitechapel.core.auxiliary_target import AuxiliaryTarget
from whitechapel.core.graph_head import GraphHead
from whitechapel.core.graph_spec import GraphSpec
from whitechapel.core.node_type import NodeType
from whitechapel.toy.toy_board import LINKS
from whitechapel.toy.toy_side import ToySide

PRIVILEGED_FIELDS = {ToySide.runner: (), ToySide.chaser: ("home",)}
AUXILIARY = {ToySide.runner: (), ToySide.chaser: (AuxiliaryTarget("home", "home", "cell"),)}


@cache
def graphSpec(side: ToySide) -> GraphSpec:
    """The side's graph; the same object every time (the networks cache by it)."""
    links = np.array(LINKS, dtype=np.int64).T
    cells, heads = (NodeType("cell", "cells"),), (GraphHead("cell", 1),)
    return GraphSpec(cells, (links,), heads, 0, PRIVILEGED_FIELDS[side], auxiliary=AUXILIARY[side])
