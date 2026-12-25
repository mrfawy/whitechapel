import random

from thoth.core.policy_registry import POLICIES
from thoth.core.scripted_policy import ScriptedPolicy
from toychase.greedy_bot import towards
from toychase.toy_env import TRAIL, ToyEnv
from toychase.toy_side import ToySide


@POLICIES.register(ToySide.chaser, "tracker")
class TrackerBot(ScriptedPolicy[ToyEnv]):
    """A chaser that follows the runner's trail (where it just was): the bot
    that reads an optional part of the env."""

    reads = frozenset({TRAIL})

    def act(self, env: ToyEnv, rng: random.Random) -> int:
        trail = env.trailNodes()
        return towards(env, trail[0] if trail else env.positions[ToySide.runner], rng)
