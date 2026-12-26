from dataclasses import dataclass

from toychase.tictactoe_side import TicTacToeSide


@dataclass(frozen=True)
class TicTacToeView:
    """What a seat of the toy tic-tac-toe knows: the whole board (each cell's
    mark, None: empty), and which seat it is."""

    board: tuple[TicTacToeSide | None, ...]
    seat: TicTacToeSide
