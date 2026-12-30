import functools
import random

from thoth.core.oracle_registry import ORACLES
from thoth.core.scripted_policy import ScriptedPolicy
from toychase.tictactoe_env import CELLS, TicTacToeEnv, lineOwnerOf
from toychase.tictactoe_side import TicTacToeSide

Board = tuple[TicTacToeSide | None, ...]


@ORACLES.register(TicTacToeSide.cross, "minimax")
@ORACLES.register(TicTacToeSide.nought, "minimax")
class MinimaxOracle(ScriptedPolicy[TicTacToeEnv]):
    """Perfect tic-tac-toe, the symmetric game's oracle for the tests: every
    game searched to its end, a cell of the best result for the seat to move,
    ties drawn from `rng`. Two of them always draw."""

    def act(self, env: TicTacToeEnv, rng: random.Random) -> int:
        board, seat = tuple(env.board), env.sideToMove()
        results = {cell: -result(marked(board, cell, seat), seat.opponent) for cell in env.legalActions()}
        best = max(results.values())
        return rng.choice([cell for cell, value in results.items() if value == best])


@functools.cache
def result(board: Board, toMove: TicTacToeSide) -> int:
    """The game's result for the seat to move, both seats playing perfectly: 1 a win, 0 a draw, -1 a loss."""
    if lineOwnerOf(board) is not None:
        return -1  # the line is the seat's that just moved
    empty = [cell for cell in range(CELLS) if board[cell] is None]
    if not empty:
        return 0
    return max(-result(marked(board, cell, toMove), toMove.opponent) for cell in empty)


def marked(board: Board, cell: int, seat: TicTacToeSide) -> Board:
    """`board` with `cell` marked by `seat`."""
    return board[:cell] + (seat,) + board[cell + 1 :]
