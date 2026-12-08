from dataclasses import dataclass

from whitechapel.agents.networks import NetworkSpec
from whitechapel.core.side import Side


@dataclass(frozen=True)
class Candidate:
    """One architecture in a network selection: its stable id ("<side>-<number>": "jack-1", "police-4"),
    its side and its network."""

    id: str
    side: Side
    network: NetworkSpec
