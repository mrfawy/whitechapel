"""The policy interface: anything that chooses actions for one side.

Scripted rules and trained networks implement the same interface, so either can
stand in for the other: an opponent in training (rl/single_agent.py), a player in
`make play`, a member of a self-play pool (doc/rl-review.md R6).
"""

import random
from abc import ABC, abstractmethod

from rl.policies.game_view import GameView
from rl.side import Side


class Policy(ABC):
    """Chooses actions for one side (`self.side`).

    A policy may read only what its side knows: the observation for networks;
    for scripted rules, the game state a player of that side can see (Jack: his
    location, his hideout, the board; police: the public board and their belief).
    """

    readsBelief: bool = False  # True if it reads the police belief: the env must track it

    def __init__(self, side: Side):
        self.side = Side(side)

    @property
    def name(self) -> str:
        return type(self).__name__

    def startEpisode(self, rng: random.Random) -> None:
        """Called before each episode (game) the policy plays; nothing by default."""
        return

    @abstractmethod
    def act(self, env: GameView, rng: random.Random) -> int:
        """A legal action for `self.side`, whose turn it is in `env`."""

    def __repr__(self) -> str:
        return f"{self.name}({self.side.value})"
