import random
from collections.abc import Sequence
from typing import Any

from whitechapel.core.policy import Policy
from whitechapel.core.side import Side


class PolicyMix:
    """Several policies of one side, one of them per episode, drawn by weight:
    the opponent mix a league main trains against (doc/rl-review.md R6.3), or
    a training run's pool (train/opponent_pool.py). It reads what any member reads."""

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
        self.current = self.members[0]

    @property
    def name(self) -> str:
        return f"mix of {len(self.members)}"

    @property
    def label(self) -> str:
        return self.name

    def startEpisode(self, rng: random.Random) -> None:
        self.current = rng.choices(self.members, weights=self.weights)[0]
        self.current.startEpisode(rng)

    def act(self, env: Any, rng: random.Random) -> int:
        return self.current.act(env, rng)

    def topActions(self, env: Any, k: int, rng: random.Random) -> list[tuple[int, float | None]]:
        return self.current.topActions(env, k, rng)

    def __repr__(self) -> str:
        return f"{self.name}({self.side.value})"
