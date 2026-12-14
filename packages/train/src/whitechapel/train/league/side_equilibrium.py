from dataclasses import dataclass


@dataclass(frozen=True)
class SideEquilibrium:
    """One side's part of an Equilibrium, by player id: its mix (`weights`) and
    each player's rating against the other side's mix (`ratings`)."""

    weights: dict[int, float]
    ratings: dict[int, float]
