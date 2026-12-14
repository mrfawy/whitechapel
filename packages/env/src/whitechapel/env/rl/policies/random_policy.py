import random

from whitechapel.core.policy_registry import POLICIES
from whitechapel.core.scripted_policy import ScriptedPolicy
from whitechapel.env.rl.policies.game_view import GameView
from whitechapel.env.rl.side import Side


@POLICIES.register(Side.jack, "random")
@POLICIES.register(Side.police, "random")
class RandomPolicy(ScriptedPolicy[GameView]):
    """Any legal action, uniformly. Plays either side."""

    def act(self, env: GameView, rng: random.Random) -> int:
        return rng.choice(env.legalActions())
