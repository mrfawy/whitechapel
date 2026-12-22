import random
from collections.abc import Mapping, Sequence

from whitechapel.core.policy import Policy
from whitechapel.core.side import Side
from whitechapel.train.policy_maker import PolicyMaker


class PolicyMix:
    """Several players of one population, one of them per episode drawn by
    weight, each made for every seat its population plays: the self-play
    league's opponent mix (doc/rl-review.md R6.3), and a training run's one
    opponent (a mix of one). It reads what any member reads (train/opponents.py)."""

    def __init__(self, members: Mapping[Side, Sequence[Policy]], weights: Sequence[float]):
        counts = {len(players) for players in members.values()}
        if not members or counts != {len(weights)} or not weights:
            raise ValueError("a mix needs members for each seat and one weight each")
        self.members = {seat: list(players) for seat, players in members.items()}
        total = float(sum(weights))
        self.weights = [w / total for w in weights]
        self.reads: frozenset[str] = frozenset().union(*(m.reads for ms in self.members.values() for m in ms))

    @classmethod
    def of(
        cls, makePolicy: PolicyMaker, seats: Sequence[Side], specs: Sequence[str], weights: Sequence[float]
    ) -> "PolicyMix":
        """A mix of these players (bot names or checkpoints), each made for each of `seats`."""
        return cls({seat: [makePolicy(seat, spec) for spec in specs] for seat in seats}, weights)

    @property
    def name(self) -> str:
        return f"mix of {len(self.weights)}" if len(self.weights) > 1 else next(iter(self.members.values()))[0].name

    def next(self, seat: Side, rng: random.Random) -> Policy:
        if seat not in self.members:
            raise ValueError(f"{self.name} plays {sorted(s.value for s in self.members)}, not {seat.value}")
        return rng.choices(self.members[seat], weights=self.weights)[0]

    def __repr__(self) -> str:
        return f"{self.name}({', '.join(sorted(s.value for s in self.members))})"
