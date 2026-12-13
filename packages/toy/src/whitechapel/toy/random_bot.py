import random

from whitechapel.core.policy_registry import registerPolicy
from whitechapel.core.scripted_policy import ScriptedPolicy
from whitechapel.toy.toy_env import ToyEnv
from whitechapel.toy.toy_side import ToySide


@registerPolicy(ToySide.runner, "random")
@registerPolicy(ToySide.chaser, "random")
class RandomBot(ScriptedPolicy[ToyEnv]):
    """Any legal move, uniformly; either side."""

    def act(self, env: ToyEnv, rng: random.Random) -> int:
        return rng.choice(env.legalActions())
