"""The keep rule: an agent is kept when its score on the benchmark exceeds its
population's kept best's beyond the noise of their difference (the trainer's
one rule, train/estimate.py); a population's first agent is kept, there being
nothing to compare it with."""

from thoth.train.estimate import Estimate


def isKept(score: Estimate, keptBest: Estimate | None) -> bool:
    """Whether an agent of this score is kept, against its population's kept best's (None: it has none)."""
    return keptBest is None or score.clearlyAbove(keptBest)
