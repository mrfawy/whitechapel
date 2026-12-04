from dataclasses import dataclass

from rl.networks import NetworkSpec
from rl.side import Side


@dataclass(frozen=True)
class Candidate:
    """One architecture in an experiment: its stable id ("jack-1", "police-4"),
    its side and its network."""

    id: str
    side: Side
    network: NetworkSpec
