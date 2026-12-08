from dataclasses import dataclass


@dataclass
class Equilibrium:
    """A Nash equilibrium of the league's meta-game, by side value and player id.

    `weights[side]`: that side's equilibrium mix (the opponent mix the other side
    trains against). `ratings[side]`: each player's win rate against the other
    side's mix (Nash averaging: copies and weak players don't inflate it).
    `value`: the first side's win rate when both sides play their mix."""

    weights: dict[str, dict[int, float]]
    ratings: dict[str, dict[int, float]]
    value: float
