import networkx as nx
import numpy as np


class UntrackedBelief:
    """The police belief of a game that doesn't track it (a PoliceBelief): no
    listeners and no cost, for runs where nobody reads it, e.g. Jack training
    against belief-free bots. Every query raises, rather than answer wrongly."""

    tracked = False

    def locationBelief(self) -> np.ndarray:
        raise _untracked()

    def hideoutBelief(self) -> np.ndarray:
        raise _untracked()

    def visitedShare(self) -> np.ndarray:
        raise _untracked()

    def depletions(self) -> int:
        raise _untracked()

    def navGraph(self) -> nx.DiGraph:
        raise _untracked()


def _untracked() -> RuntimeError:
    return RuntimeError("this game doesn't track the police belief (belief=None)")
