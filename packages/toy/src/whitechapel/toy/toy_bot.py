import random
from abc import ABC, abstractmethod
from typing import ClassVar

from whitechapel.toy.toy_env import ToyEnv
from whitechapel.toy.toy_side import ToySide


class ToyBot(ABC):
    """A scripted policy of the toy game (core.policy.Policy), named as
    ToyGame.bot takes it."""

    botName: ClassVar[str]
    reads: frozenset[str] = frozenset()

    def __init__(self, side: ToySide):
        self.side = ToySide(side)

    @property
    def name(self) -> str:
        return self.botName

    @property
    def label(self) -> str:
        return self.name

    def startEpisode(self, rng: random.Random) -> None:
        return

    @abstractmethod
    def act(self, env: ToyEnv, rng: random.Random) -> int: ...

    def topActions(self, env: ToyEnv, k: int, rng: random.Random) -> list[tuple[int, float | None]]:
        """One action, with no probability, from its own generator seeded from `rng`."""
        return [(self.act(env, random.Random(rng.random())), None)]

    def __repr__(self) -> str:
        return f"{self.name}({self.side.value})"
