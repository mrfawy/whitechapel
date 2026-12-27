import random

from connectfour.column_threats import columnThreats, forcedColumns, unforcedColumns
from connectfour.connect_four_env import ConnectFourEnv
from connectfour.connect_four_side import ConnectFourSide
from thoth.core.policy_registry import POLICIES
from thoth.core.scripted_policy import ScriptedPolicy


@POLICIES.register(ConnectFourSide.red, "careful")
@POLICIES.register(ConnectFourSide.yellow, "careful")
class CarefulBot(ScriptedPolicy[ConnectFourEnv]):
    """One move ahead, for either seat alike, from its own board
    (column_threats.py): a column that wins at once, else one that blocks the
    other's win there, else one that doesn't hand the other a win on top of
    it, else any; ties drawn from `rng`."""

    def act(self, env: ConnectFourEnv, rng: random.Random) -> int:
        threats = columnThreats(env.sideView(env.sideToMove()).board)
        legal = env.legalActions()
        return rng.choice(forcedColumns(threats) or unforcedColumns(threats, legal) or legal)
