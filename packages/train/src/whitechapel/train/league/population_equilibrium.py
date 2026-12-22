from dataclasses import dataclass


@dataclass(frozen=True)
class PopulationEquilibrium:
    """One population's part of an Equilibrium, by player id: its mix (`weights`)
    and each player's rating against its opponents' mix (`ratings`)."""

    weights: dict[int, float]
    ratings: dict[int, float]
