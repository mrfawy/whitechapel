import random

from whitechapel.core.policy_registry import registerPolicy
from whitechapel.toy.toy_bot import ToyBot
from whitechapel.toy.toy_env import ToyEnv
from whitechapel.toy.toy_side import ToySide


@registerPolicy(ToySide.runner, "random")
@registerPolicy(ToySide.chaser, "random")
class RandomBot(ToyBot):
    """Any legal move, uniformly; either side."""

    botName = "random"

    def act(self, env: ToyEnv, rng: random.Random) -> int:
        return rng.choice(env.legalActions())
