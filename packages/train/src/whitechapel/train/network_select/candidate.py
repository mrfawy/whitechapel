from dataclasses import dataclass

from whitechapel.agents.networks import NetworkSpec


@dataclass(frozen=True)
class Candidate:
    """One architecture in a network selection: its stable id ("<population>-<number>":
    "player.jack-1", "player-4"), the name of the population it plays for
    (core/population.py) and its network."""

    id: str
    population: str
    network: NetworkSpec
