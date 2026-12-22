import random

from whitechapel.core.policy_registry import POLICIES
from whitechapel.core.scripted_policy import ScriptedPolicy
from whitechapel.toy.connect_four.connect_four_env import ConnectFourEnv
from whitechapel.toy.connect_four.connect_four_seat import ConnectFourSeat


@POLICIES.register(ConnectFourSeat.red, "random")
@POLICIES.register(ConnectFourSeat.yellow, "random")
class RandomDropBot(ScriptedPolicy[ConnectFourEnv]):
    """Any column not full, uniformly; either seat."""

    def act(self, env: ConnectFourEnv, rng: random.Random) -> int:
        return rng.choice(env.legalActions())
