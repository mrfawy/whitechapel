from dataclasses import dataclass

import numpy as np

from whitechapel.train.estimate import Estimate
from whitechapel.train.win_record import WinRecord


@dataclass(frozen=True, eq=False)
class HoldoutScore:
    """How the student does on decisions it didn't train on, decision by
    decision: whether its likeliest move is the teacher's label (`agreed`), and
    its critic's squared error on the returns it is judged on (`errors`,
    Demonstrations.judged)."""

    agreed: np.ndarray
    errors: np.ndarray

    @property
    def agreement(self) -> Estimate:
        """The share of agreed decisions, with its noise."""
        return WinRecord(float(self.agreed.sum()), len(self.agreed)).estimate()

    @property
    def valueLoss(self) -> float:
        return float(self.errors.mean()) if len(self.errors) else 0.0

    def improvesOn(self, best: "HoldoutScore") -> bool:
        """Better than `best`, scored on the same decisions, beyond noise: in
        agreement, or in the critic's error. Compared decision by decision (a
        paired difference), so a real gain shows even on a small held-out set."""
        return _clearGain(self.agreed.astype(float) - best.agreed) or _clearGain(best.errors - self.errors)

    def bestOf(self, other: "HoldoutScore") -> "HoldoutScore":
        """The better of each, on the same decisions: the higher agreement, the lower error."""
        agreed = max(self.agreed, other.agreed, key=lambda a: a.mean())
        errors = min(self.errors, other.errors, key=lambda e: e.mean() if len(e) else 0.0)
        return HoldoutScore(agreed, errors)


def _clearGain(differences: np.ndarray) -> bool:
    """Whether the mean of per-decision gains is above zero beyond noise."""
    if len(differences) < 2:
        return False
    gain = Estimate(float(differences.mean()), float(differences.var()) / len(differences))
    return gain.value > gain.margin
