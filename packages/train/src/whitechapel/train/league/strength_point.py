import math
from dataclasses import dataclass, field

from whitechapel.train.league.models import Role


@dataclass(frozen=True)
class StrengthPoint:
    """A snapshot's strength (doc/rl-review.md R6.4): its wins over its games
    against the fixed pool (the other side's pool), by the
    generation it joined."""

    playerId: int
    generation: int
    role: Role
    wins: int
    games: int
    active: bool = field(kw_only=True)

    @property
    def rate(self) -> float:
        return self.wins / self.games if self.games else 0.0

    @property
    def interval(self) -> tuple[float, float]:
        """The rate's 95% interval (Wilson's, sound near 0% and 100%)."""
        if not self.games:
            return 0.0, 1.0
        z, n, p = 1.96, self.games, self.rate
        centre = (p + z * z / (2 * n)) / (1 + z * z / n)
        half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
        return max(0.0, centre - half), min(1.0, centre + half)
