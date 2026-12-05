from dataclasses import dataclass

from agents.networks import NetworkSpec
from rl.side import Side


@dataclass(frozen=True)
class Candidate:
    """One architecture in a network selection: its stable id ("jack-1", "police-4"),
    its side and its network."""

    id: str
    side: Side
    network: NetworkSpec
