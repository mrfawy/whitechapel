"""The toy chase's observation as a graph (core.graph_spec.GraphSpec): one node
per cell, one kind of link (the board's), one move action per cell, alike for
both sides. The chaser's critic also reads where home is (privileged), and
the chaser's network may learn, in training, to predict it (an auxiliary
target, with no prior)."""

from dataclasses import replace
from functools import cache

import numpy as np

from thoth.core.auxiliary_target import AuxiliaryTarget
from thoth.core.graph_head import GraphHead
from thoth.core.graph_spec import GraphSpec
from thoth.core.node_type import NodeType
from toychase.toy_board import LINKS

HOME = "home"  # the chaser critic's privileged field, and the auxiliary target's name


@cache
def actorGraph() -> GraphSpec:
    """Either side's graph; the same object every time (the networks cache by it)."""
    links = np.array(LINKS, dtype=np.int64).T
    return GraphSpec((NodeType("cell", "cells"),), (links,), (GraphHead("cell", 1),), 0)


@cache
def chaserCriticGraph() -> GraphSpec:
    """The chaser critic's graph: the actor's, home as a feature per cell, and home
    as a target the chaser's network may learn."""
    return replace(actorGraph(), privileged=(HOME,), auxiliary=(AuxiliaryTarget(HOME, HOME, "cell"),))
