import math
from dataclasses import dataclass

from thoth.train.estimate import NOISE_Z, Estimate


@dataclass(frozen=True)
class WinRecord:
    """Wins over games, from one player's side (a draw counting half a win)."""

    wins: float
    games: int

    @property
    def rate(self) -> float:
        """The share of the games won (0 before any game)."""
        return self.wins / self.games if self.games else 0.0

    def estimate(self) -> Estimate:
        """The rate, with its binomial variance (0 without games)."""
        variance = self.rate * (1 - self.rate) / self.games if self.games else 0.0
        return Estimate(self.rate, variance)

    def interval(self) -> tuple[float, float]:
        """The rate's interval (Wilson's, sound near 0% and 100%), NOISE_Z wide."""
        if not self.games:
            return 0.0, 1.0
        z, n, p = NOISE_Z, self.games, self.rate
        centre = (p + z * z / (2 * n)) / (1 + z * z / n)
        half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
        return max(0.0, centre - half), min(1.0, centre + half)

    def __add__(self, other: "WinRecord") -> "WinRecord":
        return WinRecord(self.wins + other.wins, self.games + other.games)
