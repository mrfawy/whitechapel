import math
from collections.abc import Sequence
from dataclasses import dataclass

# "Beyond noise" is two standard errors (doc/rl-review.md, section 7): every
# margin, interval and "clearly above" in the trainer uses this one value.
NOISE_Z = 2.0


@dataclass(frozen=True)
class Estimate:
    """A measured value with its variance: a win rate, a rating, a mean of them."""

    value: float
    variance: float

    @property
    def margin(self) -> float:
        """The value's noise: NOISE_Z standard errors."""
        return NOISE_Z * math.sqrt(self.variance)

    def minus(self, other: "Estimate") -> "Estimate":
        """The difference of two independent estimates: their variances add."""
        return Estimate(self.value - other.value, self.variance + other.variance)

    def clearlyAbove(self, other: "Estimate") -> bool:
        """Above `other` beyond noise: the difference exceeds its own margin."""
        difference = self.minus(other)
        return difference.value > difference.margin

    @staticmethod
    def mean(estimates: Sequence["Estimate"]) -> "Estimate":
        """The mean of independent estimates, with its variance."""
        count = len(estimates)
        return Estimate(sum(e.value for e in estimates) / count, sum(e.variance for e in estimates) / count**2)
