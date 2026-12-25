from enum import Enum


class TicTacToeSide(str, Enum):
    """The toy tic-tac-toe's seats, crosses first; a str enum, so also a PettingZoo agent id."""

    cross = "cross"
    nought = "nought"

    @property
    def opponent(self) -> "TicTacToeSide":
        return TicTacToeSide.nought if self is TicTacToeSide.cross else TicTacToeSide.cross
