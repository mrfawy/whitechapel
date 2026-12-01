from dataclasses import dataclass

from training.league.models import Role


@dataclass(frozen=True)
class RatingPoint:
    """One snapshot on the league's progress plots (doc/rl-review.md R6.4): the
    generation it joined, its role, its rating now (its win rate against the
    other side's Nash mix; a pruned one keeps the rating it left with), and
    its win rate against the other side's sensible bot."""

    playerId: int
    generation: int
    role: Role
    rating: float
    active: bool
    vsBot: float | None  # None: it never played that bot
