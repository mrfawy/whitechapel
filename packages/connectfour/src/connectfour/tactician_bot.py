import random

import numpy as np

from connectfour.column_forks import allowsAFork, forks
from connectfour.column_threats import columnThreats, forcedColumns, unforcedColumns
from connectfour.connect_four_env import ConnectFourEnv
from connectfour.connect_four_side import ConnectFourSide
from thoth.core.policy_registry import POLICIES
from thoth.core.scripted_policy import ScriptedPolicy


@POLICIES.register(ConnectFourSide.red, "tactician")
@POLICIES.register(ConnectFourSide.yellow, "tactician")
class TacticianBot(ScriptedPolicy[ConnectFourEnv]):
    """Two moves ahead, for either seat alike, from its own board: a win at
    once, else a block, else a drop that leaves two wins at once (a fork),
    else a safe drop (no win handed over on top, no fork allowed), else one
    that only hands over no win, else any; ties drawn from `rng`."""

    def act(self, env: ConnectFourEnv, rng: random.Random) -> int:
        board = env.sideView(env.sideToMove()).board
        threats = columnThreats(board)
        legal = env.legalActions()
        return rng.choice(forcedColumns(threats) or self.unforced(board, unforcedColumns(threats, legal)) or legal)

    def unforced(self, board: np.ndarray, unforced: list[int]) -> list[int]:
        """Among the drops that hand over no win: the forks, else the ones that allow none, else all."""
        forking = [column for column in unforced if forks(board, column)]
        safe = [column for column in unforced if not allowsAFork(board, column)]
        return forking or safe or unforced
