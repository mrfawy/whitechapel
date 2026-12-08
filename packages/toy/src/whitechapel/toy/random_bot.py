import random

from whitechapel.toy.toy_bot import ToyBot
from whitechapel.toy.toy_env import ToyEnv


class RandomBot(ToyBot):
    """Any legal move, uniformly; either side."""

    botName = "random"

    def act(self, env: ToyEnv, rng: random.Random) -> int:
        return rng.choice(env.legalActions())
