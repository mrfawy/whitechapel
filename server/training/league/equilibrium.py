from dataclasses import dataclass

from rl.side import Side


@dataclass
class Equilibrium:
    """A Nash equilibrium of the league's meta-game, by player id.

    `weights[side]`: that side's equilibrium mix (the opponent mix the other side
    trains against). `ratings[side]`: each player's win rate against the other
    side's mix (Nash averaging: copies and weak players don't inflate it).
    `value`: Jack's win rate when both sides play their mix."""

    weights: dict[Side, dict[int, float]]
    ratings: dict[Side, dict[int, float]]
    value: float
