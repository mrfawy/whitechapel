import random

from whitechapel.toy.toy_bot import ToyBot
from whitechapel.toy.toy_side import ToySide


class FixedPolicy(ToyBot):
    """A policy that always plays one action and counts its episodes."""

    botName = "fixed"

    def __init__(self, side: ToySide, action: int, reads: frozenset[str] = frozenset()):
        super().__init__(side)
        self.action = action
        self.reads = reads
        self.episodes = 0

    def startEpisode(self, rng: random.Random) -> None:
        self.episodes += 1

    def act(self, env, rng: random.Random) -> int:
        return self.action
