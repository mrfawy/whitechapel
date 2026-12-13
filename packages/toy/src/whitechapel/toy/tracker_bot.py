import random

from whitechapel.core.policy_registry import registerPolicy
from whitechapel.core.scripted_policy import ScriptedPolicy
from whitechapel.toy.greedy_bot import towards
from whitechapel.toy.toy_env import TRAIL, ToyEnv
from whitechapel.toy.toy_side import ToySide


@registerPolicy(ToySide.chaser, "tracker")
class TrackerBot(ScriptedPolicy[ToyEnv]):
    """A chaser that follows the runner's trail (where it just was): the bot
    that reads an optional part of the env."""

    reads = frozenset({TRAIL})

    def act(self, env: ToyEnv, rng: random.Random) -> int:
        trail = env.trailNodes()
        return towards(env, trail[0] if trail else env.positions[ToySide.runner], rng)
