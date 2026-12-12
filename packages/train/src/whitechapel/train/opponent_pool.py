from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

from whitechapel.core.policy import Policy
from whitechapel.core.side import Side
from whitechapel.train.policy_mix import PolicyMix


@dataclass(frozen=True)
class OpponentPool:
    """What a training run plays against (make train's `opponent` and `weights`):
    one opponent, or several of one side with each one's share of the episodes.
    Each is a spec: a bot name or a checkpoint .pt."""

    specs: tuple[str, ...]
    weights: tuple[float, ...]

    def __post_init__(self):
        if not self.specs:
            raise ValueError("a pool needs an opponent")
        if len(self.weights) != len(self.specs):
            raise ValueError(f"{len(self.specs)} opponents and {len(self.weights)} weights: give one weight each")
        if any(w < 0 for w in self.weights) or sum(self.weights) <= 0:
            raise ValueError(f"weights are shares of the episodes: none negative, not all 0 ({list(self.weights)})")

    @staticmethod
    def of(specs: Sequence[str], weights: Sequence[float] = ()) -> "OpponentPool":
        """The pool of these opponents; equal shares when no weights are given."""
        return OpponentPool(tuple(specs), tuple(weights) if weights else (1.0,) * len(specs))

    @property
    def label(self) -> str:
        """The opponent in the run's name and record: the one spec, or mix-of-<n>."""
        return self.specs[0] if len(self.specs) == 1 else f"mix-of-{len(self.specs)}"

    def shares(self) -> list[tuple[str, float]]:
        """Each opponent with its share of the episodes (the weights summing to 1)."""
        total = sum(self.weights)
        return [(spec, weight / total) for spec, weight in zip(self.specs, self.weights, strict=True)]

    def describe(self) -> str:
        """e.g. "jack-run-a 60%, heuristic 40%": a checkpoint by its run folder."""
        return ", ".join(f"{shortName(spec)} {share:.0%}" for spec, share in self.shares())

    def policy(self, makePolicy: Callable[[Side, str], Policy], side: Side) -> Policy:
        """The opponent the learner plays: the one policy, or a mix drawing one per episode by weight."""
        if len(self.specs) == 1:
            return makePolicy(side, self.specs[0])
        return PolicyMix([makePolicy(side, spec) for spec in self.specs], list(self.weights))


def shortName(spec: str) -> str:
    """A bot by its name, a checkpoint by its run folder (training/checkpoints/<run>/last.pt is <run>)."""
    return (Path(spec).parent.name or Path(spec).stem) if spec.endswith(".pt") else spec
