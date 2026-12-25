from dataclasses import dataclass


@dataclass(frozen=True)
class NodeType:
    """One kind of node in a side's observation graph (Whitechapel: spots,
    crossings). `name` names the network parts that read or score these nodes
    (`<name>In`, `<name>Head`): trained weights carry those names, so a game
    never renames a node type. `key` is the observation's table of these nodes,
    (nodes, features)."""

    name: str
    key: str
