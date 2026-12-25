import random

from thoth.core.policy_registry import POLICIES
from thoth.core.scripted_policy import ScriptedPolicy
from toychase.toy_env import ToyEnv
from toychase.toy_side import ToySide


@POLICIES.register(ToySide.runner, "random")
@POLICIES.register(ToySide.chaser, "random")
class RandomBot(ScriptedPolicy[ToyEnv]):
    """Any legal move, uniformly; either side."""

    def act(self, env: ToyEnv, rng: random.Random) -> int:
        return rng.choice(env.legalActions())
