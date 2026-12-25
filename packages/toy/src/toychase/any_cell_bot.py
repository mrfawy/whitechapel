import random

from thoth.core.policy_registry import POLICIES
from thoth.core.scripted_policy import ScriptedPolicy
from toychase.tictactoe_env import TicTacToeEnv
from toychase.tictactoe_side import TicTacToeSide


@POLICIES.register(TicTacToeSide.cross, "random")
@POLICIES.register(TicTacToeSide.nought, "random")
class AnyCellBot(ScriptedPolicy[TicTacToeEnv]):
    """Any empty cell, uniformly."""

    def act(self, env: TicTacToeEnv, rng: random.Random) -> int:
        return rng.choice(env.legalActions())
