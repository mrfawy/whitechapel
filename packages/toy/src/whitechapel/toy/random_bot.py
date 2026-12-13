import random

from whitechapel.core.policy_registry import POLICIES
from whitechapel.core.scripted_policy import ScriptedPolicy
from whitechapel.toy.toy_env import ToyEnv
from whitechapel.toy.toy_side import ToySide


@POLICIES.register(ToySide.runner, "random")
@POLICIES.register(ToySide.chaser, "random")
class RandomBot(ScriptedPolicy[ToyEnv]):
    """Any legal move, uniformly; either side."""

    def act(self, env: ToyEnv, rng: random.Random) -> int:
        return rng.choice(env.legalActions())
