import random
from abc import ABC, abstractmethod
from typing import Any, Generic, TypeVar

import numpy as np

from whitechapel.core.policy_registry import POLICIES
from whitechapel.core.side import Side

ViewT = TypeVar("ViewT")  # what the game's scripted policies read (Whitechapel's GameView, the toy's env)


class ScriptedPolicy(ABC, Generic[ViewT]):
    """A game's scripted rules as a Policy (core/policy.py): one action, with no
    probability, drawn from its own generator seeded from the caller's. Every
    game's bots are one of these (`act` is the rules), registered by side and
    name (core/policy_registry.py), and named by that name.

    A scripted policy reads only what its side may know: for Whitechapel's
    police, the public board and their belief; for Jack, also his position and
    hideout. A benchmark (a league's, never a player) is the one exception."""

    reads: frozenset[str] = frozenset()  # the env's optional parts it reads: the env must run them

    def __init__(self, side: Side):
        self.side = side

    @property
    def name(self) -> str:
        """The name it is registered under (a test's own rules: its class's)."""
        return POLICIES.nameOf(type(self)) or type(self).__name__

    @property
    def label(self) -> str:
        """The policy for people: its name."""
        return self.name

    def startEpisode(self, rng: random.Random) -> None:
        """Called before each episode (game) it plays; nothing by default."""
        return

    @abstractmethod
    def act(self, env: ViewT, rng: random.Random) -> int:
        """A legal action for `self.side`, whose turn it is in `env`."""

    def topActions(self, env: ViewT, k: int, rng: random.Random) -> list[tuple[int, float | None]]:
        """Its one action, with no probability, from its own generator seeded from `rng`."""
        return [(self.act(env, random.Random(rng.random())), None)]

    def auxiliary(self, env: Any) -> dict[str, np.ndarray]:
        """Nothing: rules predict no hidden facts."""
        return {}

    def __repr__(self) -> str:
        return f"{self.name}({self.side.value})"
