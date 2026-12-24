import math
from collections.abc import Iterable
from dataclasses import dataclass, field

import numpy as np

FLOOR = 1e-6  # the least probability a spot counts as having: a weight below it is none, and its log stays finite


@dataclass
class SpotScores:
    """How well distributions over the spots located Jack, one per position:
    the rank of his true spot among them (1: the likeliest), how many spots
    they gave weight to, and their "one of N", exp of the mean -log p of the
    truth, as an auxiliary head's training measures it (`one_of_n`,
    agents/networks/auxiliary_loss.py): as if each were sure Jack is on one of
    N spots, equally."""

    ranks: list[int] = field(default_factory=list)
    weighted: list[int] = field(default_factory=list)
    surprisals: list[float] = field(default_factory=list)

    @classmethod
    def joined(cls, scores: Iterable["SpotScores"]) -> "SpotScores":
        """The scores of every position of all of `scores`."""
        whole = cls()
        for part in scores:
            whole.ranks += part.ranks
            whole.weighted += part.weighted
            whole.surprisals += part.surprisals
        return whole

    def add(self, distribution: np.ndarray, truth: int) -> None:
        """One position's distribution, Jack on spot `truth`."""
        probabilities = distribution / max(float(distribution.sum()), FLOOR)
        self.ranks.append(1 + int(np.sum(probabilities > probabilities[truth])))
        self.weighted.append(int(np.sum(probabilities >= FLOOR)))
        self.surprisals.append(-math.log(max(float(probabilities[truth]), FLOOR)))

    def summary(self) -> dict[str, float] | None:
        """The positions scored, the mean rank and spots weighted, and the one
        of N; None for no position."""
        if not self.ranks:
            return None
        return {
            "positions": len(self.ranks),
            "rank": float(np.mean(self.ranks)),
            "spots": float(np.mean(self.weighted)),
            "oneOfN": math.exp(float(np.mean(self.surprisals))),
        }
