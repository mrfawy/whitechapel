from dataclasses import dataclass

from thoth.core.metrics import WIN
from thoth.core.side import Side
from thoth.train.tally import Tally


@dataclass(frozen=True)
class SeatMeasurement:
    """An agent's games in `seat` against the other seat's oracle, by its
    name (None: that seat has none, so the seat isn't measured), and perfect
    play's: the seat's own oracle against it (None: the seat has none, so
    there is no ceiling)."""

    seat: Side
    oracle: str | None
    agent: Tally | None
    ceiling: Tally | None

    def line(self) -> str:
        """The seat in words: the agent's games, and perfect play's beside them."""
        rival = self.seat.opponent.value
        if self.oracle is None or self.agent is None:
            return f"as {self.seat.value}: not measured, {rival} has no oracle"
        perfect = "no ceiling, it has no oracle" if self.ceiling is None else _games(self.ceiling, self.seat)
        played = _games(self.agent, self.seat)
        return f"as {self.seat.value} vs {rival}'s oracle ({self.oracle}): {played}; perfect play: {perfect}"


def _games(tally: Tally, seat: Side) -> str:
    """The seat's games: its score (a draw half a win) with its interval, and its wins, draws and losses."""
    record = tally.record(WIN, seat)
    low, high = record.interval()
    wins, losses = tally.winsOf(seat), tally.winsOf(seat.opponent)
    return f"{record.rate:.0%} [{low:.0%}, {high:.0%}] ({wins} won, {tally.draws} drawn, {losses} lost)"
