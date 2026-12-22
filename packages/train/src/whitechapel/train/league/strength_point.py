from dataclasses import dataclass, field

from whitechapel.train.league.models import Role
from whitechapel.train.win_record import WinRecord


@dataclass(frozen=True)
class StrengthPoint:
    """A snapshot's strength (doc/rl-review.md R6.4): its wins over its games
    against the fixed pool (the other side's pool), by the
    generation it joined."""

    playerId: int
    generation: int
    role: Role
    wins: float  # a draw counts half
    games: int
    active: bool = field(kw_only=True)

    @property
    def record(self) -> WinRecord:
        return WinRecord(self.wins, self.games)

    @property
    def rate(self) -> float:
        return self.record.rate

    @property
    def interval(self) -> tuple[float, float]:
        """The rate's interval (Wilson's, sound near 0% and 100%)."""
        return self.record.interval()
