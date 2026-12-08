"""The policy interface: anything that chooses actions for one side.

Scripted rules and trained networks implement the same interface, so either can
stand in for the other: an opponent in training (env/rl/single_agent.py), a player in
`make play`, a member of a self-play pool (doc/rl-review.md R6).
"""

import random
from abc import ABC, abstractmethod

from whitechapel.env.rl.policies.game_view import GameView
from whitechapel.env.rl.side import Side


class Policy(ABC):
    """Chooses actions for one side (`self.side`).

    A policy may read only what its side knows: the observation for networks;
    for scripted rules, the game state a player of that side can see (Jack: his
    location, his hideout, the board; police: the public board and their belief).
    """

    reads: frozenset[str] = frozenset()  # what of the env it reads (env/rl/reads.py): the env must run it

    def __init__(self, side: Side):
        self.side = Side(side)

    @property
    def name(self) -> str:
        return type(self).__name__

    def startEpisode(self, rng: random.Random) -> None:
        """Called before each episode (game) the policy plays; nothing by default."""
        return

    @property
    def label(self) -> str:
        """The policy for people: its name (a trained one adds where it comes from)."""
        return self.name

    @abstractmethod
    def act(self, env: GameView, rng: random.Random) -> int:
        """A legal action for `self.side`, whose turn it is in `env`."""

    def topActions(self, env: GameView, k: int, rng: random.Random) -> list[tuple[int, float | None]]:
        """Up to `k` actions it would take, the likeliest first, each with its
        probability when the policy knows one. A scripted policy picks one action,
        with no probability, drawing from its own generator seeded from `rng`."""
        return [(self.act(env, random.Random(rng.random())), None)]

    def __repr__(self) -> str:
        return f"{self.name}({self.side.value})"
