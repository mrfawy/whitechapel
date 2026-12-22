from enum import Enum

from whitechapel.core.side import Side


class GameResult(Enum):
    """How a game ended for one seat: a draw is a game with no winner."""

    won = "won"
    drawn = "drawn"
    lost = "lost"

    @classmethod
    def of(cls, seat: Side, winner: Side | None) -> "GameResult":
        if winner is None:
            return cls.drawn
        return cls.won if winner == seat else cls.lost

    @property
    def sign(self) -> float:
        """+1 won, 0 drawn, -1 lost: the outcome without its weight."""
        return {GameResult.won: 1.0, GameResult.lost: -1.0}.get(self, 0.0)
