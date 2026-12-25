import random

from connectfour.connect_four_env import ConnectFourEnv
from connectfour.connect_four_side import ConnectFourSide
from thoth.core.policy_registry import POLICIES
from thoth.core.scripted_policy import ScriptedPolicy


@POLICIES.register(ConnectFourSide.red, "random")
@POLICIES.register(ConnectFourSide.yellow, "random")
class RandomBot(ScriptedPolicy[ConnectFourEnv]):
    """Any column not full, uniformly; either seat."""

    def act(self, env: ConnectFourEnv, rng: random.Random) -> int:
        return rng.choice(env.legalActions())
