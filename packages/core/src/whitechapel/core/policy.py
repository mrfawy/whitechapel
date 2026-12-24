import random
from typing import Any, Protocol

import numpy as np

from whitechapel.core.side import Side


class Policy(Protocol):
    """Whatever chooses one side's actions: a game's scripted rules, a trained
    network (agents/), a mix of them. The trainer makes them and hands them to
    the game's environment, which calls `act` on the side's turns.

    reads: the optional parts of the environment the policy needs running
    (`Game.env`); Whitechapel's police belief is one."""

    @property
    def side(self) -> Side: ...

    @property
    def reads(self) -> frozenset[str]: ...

    @property
    def name(self) -> str: ...

    @property
    def label(self) -> str:
        """The policy for people: its name, and where a trained one comes from."""
        ...

    def startEpisode(self, rng: random.Random) -> None:
        """Called before each episode the policy plays."""
        ...

    def act(self, env: Any, rng: random.Random) -> int:
        """A legal action for `side`, whose turn it is in `env` (the game's environment)."""
        ...

    def topActions(self, env: Any, k: int, rng: random.Random) -> list[tuple[int, float | None]]:
        """Up to `k` actions it would take, the likeliest first, each with its
        probability when the policy knows one (suggestions for a person)."""
        ...

    def auxiliary(self, env: Any) -> dict[str, np.ndarray]:
        """What it predicts of the game's hidden facts at the position, by the
        auxiliary target's name (`GraphSpec.auxiliary`): a distribution over the
        target's nodes. Only a network with auxiliary heads predicts any
        (doc/auxiliary-heads.md); {} for every other policy."""
        ...
