import random

from whitechapel.env.rl.policies.base import Policy
from whitechapel.env.rl.policies.game_view import GameView


class RandomPolicy(Policy):
    """Any legal action, uniformly. Plays either side."""

    def act(self, env: GameView, rng: random.Random) -> int:
        return rng.choice(env.legalActions())
