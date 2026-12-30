"""The toy tic-tac-toe as a turn-based PettingZoo (AEC) environment, crosses first.

Either seat sees the whole board (`sideView`); the observations are the
game's own representation's (tictactoe_representation.py). Actions: one per
cell, mark it; legal are the empty ones. A line
of three wins; a full board without one is a draw. The PettingZoo bookkeeping
and the rewards are TurnBasedEnv's (core/turn_based_env.py).
"""

from collections.abc import Sequence
from typing import Any

from thoth.core.episode_end import EpisodeEnd
from thoth.core.outcome_rewards import OutcomeRewards
from thoth.core.turn_based_env import TurnBasedEnv
from toychase.tictactoe_side import TicTacToeSide
from toychase.tictactoe_view import TicTacToeView

CELLS = 9  # also the representation's: tictactoe_representation.py
LINES = ((0, 1, 2), (3, 4, 5), (6, 7, 8), (0, 3, 6), (1, 4, 7), (2, 5, 8), (0, 4, 8), (2, 4, 6))


class TicTacToeEnv(TurnBasedEnv[TicTacToeSide]):
    metadata = {**TurnBasedEnv.metadata, "name": "toy_tictactoe_v0"}

    def __init__(self, rewards: OutcomeRewards | None = None):
        super().__init__((TicTacToeSide.cross, TicTacToeSide.nought), rewards or OutcomeRewards())
        self.board: list[TicTacToeSide | None] = [None] * CELLS

    def newGame(self, seed: int) -> None:
        """An empty board: every game starts alike, whatever its seed."""
        self.board = [None] * CELLS

    def sideToMove(self) -> TicTacToeSide:
        marked = sum(cell is not None for cell in self.board)
        return TicTacToeSide.cross if marked % 2 == 0 else TicTacToeSide.nought

    def legalActions(self) -> list[int]:
        return [cell for cell in range(CELLS) if self.board[cell] is None]

    def apply(self, action: int) -> None:
        if action not in self.legalActions():
            raise ValueError(f"illegal action {action}: cell {action} isn't empty")
        self.board[action] = self.sideToMove()

    def ended(self) -> tuple[EpisodeEnd, dict[str, Any]] | None:
        winner = self.lineOwner()
        if winner is not None:
            return EpisodeEnd(winner), {}
        if all(cell is not None for cell in self.board):
            return EpisodeEnd(None), {}  # a full board without a line: a draw
        return None

    def lineOwner(self) -> TicTacToeSide | None:
        """The seat with three in a line; None while nobody has."""
        return lineOwnerOf(self.board)

    def sideView(self, side: TicTacToeSide) -> TicTacToeView:
        """Either seat sees the whole board."""
        return TicTacToeView(tuple(self.board), side)


def lineOwnerOf(board: Sequence[TicTacToeSide | None]) -> TicTacToeSide | None:
    """The seat with three in a line on `board`; None while nobody has."""
    for line in LINES:
        marks = {board[cell] for cell in line}
        if len(marks) == 1 and None not in marks:
            return marks.pop()
    return None
