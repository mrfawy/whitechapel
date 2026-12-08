from dataclasses import dataclass

import numpy as np

from whitechapel.core.graph_head import GraphHead
from whitechapel.core.node_type import NodeType


@dataclass(frozen=True, eq=False)
class GraphSpec:
    """A side's observation and actions as a graph, for graph networks
    (agents/networks/gnn), from a game (`Game.graph`). Plain numpy: the game
    needs no torch to describe it.

    nodeTypes: in node order: node i of the first type is node i, the second
      type's nodes follow, and so on.
    relations: per kind of link, its links as a (2, links) array of node
      indices; each link once, in either direction, no self-links. Messages
      travel each kind with its own weights.
    heads: the actions scored per node, in the action order.
    globalActions: the actions after those, scored from all the nodes pooled
      with the globals (`globalsKey`).
    privileged: keys of the observation's "privileged" part, one value per node
      of the first type: what only the critic reads, as extra features of
      those nodes; never reordered (trained weights depend on the order).

    Compared and hashed by identity: a game gives each side's spec once, and
    the networks cache what they build from it."""

    nodeTypes: tuple[NodeType, ...]
    relations: tuple[np.ndarray, ...]
    heads: tuple[GraphHead, ...]
    globalActions: int = 0
    privileged: tuple[str, ...] = ()
    globalsKey: str = "globals"

    def __post_init__(self):
        names = [t.name for t in self.nodeTypes]
        if len(set(names)) != len(names) or any(h.nodeType not in names for h in self.heads):
            raise ValueError(f"heads {[h.nodeType for h in self.heads]} must score node types of {names}, each once")
        for links in self.relations:
            if links.ndim != 2 or links.shape[0] != 2:
                raise ValueError(f"a relation's links are a (2, links) array, not {links.shape}")
