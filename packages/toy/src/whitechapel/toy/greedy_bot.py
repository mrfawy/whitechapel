import random

from whitechapel.core.policy_registry import registerPolicy
from whitechapel.core.scripted_policy import ScriptedPolicy
from whitechapel.toy.toy_board import DISTANCES
from whitechapel.toy.toy_env import ToyEnv
from whitechapel.toy.toy_side import ToySide


@registerPolicy(ToySide.runner, "greedy")
@registerPolicy(ToySide.chaser, "greedy")
class GreedyBot(ScriptedPolicy[ToyEnv]):
    """A shortest path: the runner's home, the chaser's runner; ties drawn from `rng`."""

    def act(self, env: ToyEnv, rng: random.Random) -> int:
        target = env.home if self.side == ToySide.runner else env.positions[ToySide.runner]
        return towards(env, target, rng)


def towards(env: ToyEnv, target: int, rng: random.Random) -> int:
    """A legal move that gets closest to `target`."""
    moves = env.legalActions()
    nearest = min(DISTANCES[move][target] for move in moves)
    return rng.choice([move for move in moves if DISTANCES[move][target] == nearest])
