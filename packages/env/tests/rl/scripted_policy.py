import random
from collections.abc import Callable

from whitechapel.env.rl.env import WhitechapelEnv
from whitechapel.env.rl.policies import Policy
from whitechapel.env.rl.side import Side


class ScriptedPolicy(Policy):
    """A test's own rule as a policy: `choose(env, legal)` picks one of the legal actions."""

    def __init__(self, side: Side, choose: Callable[[WhitechapelEnv, list[int]], int]):
        super().__init__(side)
        self.choose = choose

    def act(self, env: WhitechapelEnv, rng: random.Random) -> int:
        return self.choose(env, env.legalActions())
