from typing import Protocol

import numpy as np


class PoliceBelief(Protocol):
    """The police's belief about Jack, from public information only: where he
    is now and where his hideout is, each a probability per spot idx. A game
    tracks it (BeliefTracker) or doesn't (UntrackedBelief, which answers no
    query: `tracked` says which)."""

    @property
    def tracked(self) -> bool: ...

    def locationBelief(self) -> np.ndarray:
        """Per spot idx, how likely Jack is there now (all 0 before the night's murder)."""
        ...

    def hideoutBelief(self) -> np.ndarray:
        """Per spot idx, how likely it is Jack's hideout."""
        ...

    def visitedShare(self) -> np.ndarray:
        """Per spot idx, how likely Jack has been there tonight."""
        ...

    def depletions(self) -> int:
        """How many observations no route of Jack fitted, and were left out."""
        ...

    def paths(self) -> tuple[list[int], list[tuple[int, int, float]]]:
        """The routes Jack may have taken tonight: the spots on them, and each
        move with the share of the belief that made it."""
        ...
