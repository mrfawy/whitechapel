import random

from connectfour.column_threats import columnThreats, forcedColumns
from connectfour.connect_four_env import ConnectFourEnv
from connectfour.connect_four_side import ConnectFourSide
from thoth.core.policy_registry import POLICIES
from thoth.core.scripted_policy import ScriptedPolicy


@POLICIES.register(ConnectFourSide.red, "greedy")
@POLICIES.register(ConnectFourSide.yellow, "greedy")
class GreedyBot(ScriptedPolicy[ConnectFourEnv]):
    """One move ahead, for either seat alike, from its own board
    (column_threats.py): a column that wins at once if there is one, else one
    that blocks the other seat's win there, else any column; ties drawn from
    `rng`."""

    def act(self, env: ConnectFourEnv, rng: random.Random) -> int:
        threats = columnThreats(env.sideView(env.sideToMove()).board)
        return rng.choice(forcedColumns(threats) or env.legalActions())
