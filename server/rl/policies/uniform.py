import random

from rl.env import WhitechapelEnv
from rl.policies.base import Policy


class RandomPolicy(Policy):
    """Any legal action, uniformly. Plays either side."""

    def act(self, env: WhitechapelEnv, rng: random.Random) -> int:
        return rng.choice(env.legalActions())
