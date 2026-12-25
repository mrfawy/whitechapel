from dataclasses import dataclass


@dataclass(frozen=True)
class GraphHead:
    """Actions scored from the nodes of one type: `actions` per node, from the
    node's embedding. In the action order they come kind-major (every node's
    first action, then every node's second, ...)."""

    nodeType: str  # a NodeType's name
    actions: int
