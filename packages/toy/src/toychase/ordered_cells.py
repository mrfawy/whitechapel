import random

from thoth.core.scripted_policy import ScriptedPolicy
from toychase.tictactoe_env import TicTacToeEnv
from toychase.tictactoe_side import TicTacToeSide

# each seat's cells, in order, of a tic-tac-toe game that ends in a draw (X O X / X O O / O X X)
DRAWING = {TicTacToeSide.cross: (0, 2, 3, 7, 8), TicTacToeSide.nought: (1, 4, 5, 6)}


class OrderedCells(ScriptedPolicy[TicTacToeEnv]):
    """A test's stand-in for tic-tac-toe: the first empty cell of `cells`, else any empty one."""

    def __init__(self, side: TicTacToeSide, cells: tuple[int, ...]):
        super().__init__(side)
        self.cells = cells

    def act(self, env: TicTacToeEnv, rng: random.Random) -> int:
        legal = env.legalActions()
        return next((cell for cell in self.cells if cell in legal), legal[0])
