import random

from tests.toy.greedy_bot import towards
from tests.toy.toy_bot import ToyBot
from tests.toy.toy_env import TRAIL, ToyEnv
from tests.toy.toy_side import ToySide


class TrackerBot(ToyBot):
    """A chaser that follows the runner's trail (where it just was): the bot
    that reads an optional part of the env."""

    botName = "tracker"
    reads = frozenset({TRAIL})

    def act(self, env: ToyEnv, rng: random.Random) -> int:
        trail = env.trailNodes()
        return towards(env, trail[0] if trail else env.positions[ToySide.runner], rng)
