import random

from connectfour.connect_four_env import ConnectFourEnv
from connectfour.connect_four_side import ConnectFourSide
from thoth.core.policy_registry import POLICIES
from thoth.core.scripted_policy import ScriptedPolicy


@POLICIES.register(ConnectFourSide.red, "greedy")
@POLICIES.register(ConnectFourSide.yellow, "greedy")
class GreedyBot(ScriptedPolicy[ConnectFourEnv]):
    """One move ahead: a column that wins at once if there is one, else one
    that blocks the other seat's win there, else any column; ties drawn from
    `rng`. Either seat: it plays the seat to move."""

    def act(self, env: ConnectFourEnv, rng: random.Random) -> int:
        mover = env.sideToMove()
        wins = env.winningColumns(mover)
        if wins:
            return rng.choice(wins)
        return rng.choice(env.winningColumns(mover.opponent) or env.legalActions())
