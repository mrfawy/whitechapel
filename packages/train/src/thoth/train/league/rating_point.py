from dataclasses import dataclass

from thoth.train.estimate import Estimate
from thoth.train.league.models import Role


@dataclass(frozen=True)
class RatingPoint:
    """A snapshot's rating (league_ratings.py), by the generation it joined."""

    playerId: int
    generation: int
    role: Role
    rating: Estimate
