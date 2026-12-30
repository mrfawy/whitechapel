import random

import bitbully

from connectfour.connect_four_env import COLUMNS, ConnectFourEnv
from connectfour.connect_four_side import ConnectFourSide
from thoth.core.oracle_registry import ORACLES
from thoth.core.scripted_policy import ScriptedPolicy
from thoth.core.side import Side


@ORACLES.register(ConnectFourSide.red, "solver")
@ORACLES.register(ConnectFourSide.yellow, "solver")
class SolverOracle(ScriptedPolicy[ConnectFourEnv]):
    """Perfect Connect Four, either seat: BitBully's solver (with its opening
    book) scores every column by the game's result with perfect play on, a win
    sooner the higher, and the oracle plays one of the best, its ties drawn from
    `rng`, so its games vary while it never gives up a result."""

    def __init__(self, side: Side):
        super().__init__(side)
        self.solver = bitbully.BitBully()

    def act(self, env: ConnectFourEnv, rng: random.Random) -> int:
        cells = env.cells()
        rows = [cells[row : row + COLUMNS] for row in range(0, len(cells), COLUMNS)]  # BitBully's layout too
        scores = self.solver.score_all_moves(bitbully.Board.from_array(rows))
        best = max(scores.values())
        return rng.choice([column for column, score in scores.items() if score == best])
