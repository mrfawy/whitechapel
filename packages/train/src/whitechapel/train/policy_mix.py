import random
from collections.abc import Sequence
from typing import Any

import numpy as np

from whitechapel.agents import makePolicy
from whitechapel.core.game import Game
from whitechapel.core.policy import Policy
from whitechapel.core.side import Side
from whitechapel.train.weighted_opponent import WeightedOpponent


class PolicyMix:
    """Several policies of one side, one of them per episode, drawn by weight:
    a training run's opponents (doc/rl-review.md R6.3). It reads what any
    member reads; `drawn` is the place of the member playing this episode."""

    def __init__(self, members: Sequence[Policy], weights: Sequence[float]):
        if not members or len(members) != len(weights):
            raise ValueError("a mix needs members and one weight each")
        sides = {m.side.value for m in members}
        if len(sides) != 1:
            raise ValueError(f"a mix plays one side, got {sorted(sides)}")
        self.side: Side = members[0].side
        self.members: list[Policy] = list(members)
        total = float(sum(weights))
        self.weights = [w / total for w in weights]
        self.reads: frozenset[str] = frozenset().union(*(m.reads for m in members))
        self.drawn = 0

    @classmethod
    def of(cls, game: Game, side: Side, opponents: Sequence[WeightedOpponent]) -> "PolicyMix":
        """The opponents of `side` of `game`, each made from its spec (a bot or a checkpoint), with their weights."""
        return cls([makePolicy(game, side, o.spec) for o in opponents], [o.weight for o in opponents])

    @property
    def current(self) -> Policy:
        """The member playing this episode."""
        return self.members[self.drawn]

    @property
    def name(self) -> str:
        return f"mix of {len(self.members)}"

    @property
    def label(self) -> str:
        return self.name

    def startEpisode(self, rng: random.Random) -> None:
        self.drawn = rng.choices(range(len(self.members)), weights=self.weights)[0]
        self.current.startEpisode(rng)

    def act(self, env: Any, rng: random.Random) -> int:
        return self.current.act(env, rng)

    def topActions(self, env: Any, k: int, rng: random.Random) -> list[tuple[int, float | None]]:
        return self.current.topActions(env, k, rng)

    def auxiliary(self, env: Any) -> dict[str, np.ndarray]:
        return self.current.auxiliary(env)

    def __repr__(self) -> str:
        return f"{self.name}({self.side.value})"
