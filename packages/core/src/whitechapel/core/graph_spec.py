from dataclasses import dataclass

import numpy as np

from whitechapel.core.auxiliary_target import AuxiliaryTarget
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
    auxiliary: the hidden facts a network may learn to predict in training,
      each from a privileged field (AuxiliaryTarget; doc/auxiliary-heads.md).

    Compared and hashed by identity: a game gives each side's spec once, and
    the networks cache what they build from it."""

    nodeTypes: tuple[NodeType, ...]
    relations: tuple[np.ndarray, ...]
    heads: tuple[GraphHead, ...]
    globalActions: int = 0
    privileged: tuple[str, ...] = ()
    globalsKey: str = "globals"
    auxiliary: tuple[AuxiliaryTarget, ...] = ()

    def __post_init__(self):
        names = [t.name for t in self.nodeTypes]
        if len(set(names)) != len(names) or any(h.nodeType not in names for h in self.heads):
            raise ValueError(f"heads {[h.nodeType for h in self.heads]} must score node types of {names}, each once")
        for links in self.relations:
            if links.ndim != 2 or links.shape[0] != 2:
                raise ValueError(f"a relation's links are a (2, links) array, not {links.shape}")
        self._checkTargets()

    def _checkTargets(self) -> None:
        """The auxiliary targets: each a name once, each valid."""
        targets = [target.name for target in self.auxiliary]
        if len(set(targets)) != len(targets):
            raise ValueError(f"auxiliary targets {targets}: each name once")
        for target in self.auxiliary:
            self._checkTarget(target)

    def _checkTarget(self, target: AuxiliaryTarget) -> None:
        """A target's truth is a privileged field, which holds a value per node
        of the first type, so it ranges over that type; its prior is a column."""
        if target.truth not in self.privileged:
            raise ValueError(
                f"target {target.name}: its truth {target.truth!r} is no privileged field: {self.privileged}"
            )
        if target.nodeType != self.nodeTypes[0].name:
            raise ValueError(
                f"target {target.name}: {target.nodeType!r} is not the node type the privileged fields are per node "
                f"of ({self.nodeTypes[0].name!r})"
            )
        if target.prior is not None and target.prior < 0:
            raise ValueError(f"target {target.name}: its prior is a feature column, not {target.prior}")
