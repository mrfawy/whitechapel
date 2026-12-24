from enum import Enum

from whitechapel.train.estimate import Estimate


class Verdict(str, Enum):
    """A candidate's final rate against the baseline's, beyond noise (two
    standard errors of their difference, the trainer's one rule:
    Estimate.clearlyAbove) or not."""

    better = "better"
    level = "level"
    worse = "worse"

    @classmethod
    def of(cls, candidate: Estimate, baseline: Estimate) -> "Verdict":
        if candidate.clearlyAbove(baseline):
            return cls.better
        if baseline.clearlyAbove(candidate):
            return cls.worse
        return cls.level
