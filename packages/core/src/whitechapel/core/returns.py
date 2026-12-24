"""A side's returns over a game, and how much of them a critic's values
explain: what an imitation's recordings (train/imitation/game_recorder.py),
a run's diagnostics (train/diagnostics/run_probe.py) and the `critic` probe
(probes/critic.py) compute, the same way."""

import math
from collections.abc import Sequence

import numpy as np


def discountedReturns(rewards: Sequence[float], gamma: float) -> list[float]:
    """Each decision's return: its reward plus the discounted returns after it."""
    returns, following = [], 0.0
    for reward in reversed(rewards):
        following = reward + gamma * following
        returns.append(following)
    return returns[::-1]


def explainedShare(values: Sequence[float], returns: Sequence[float]) -> float | None:
    """1 - Var(returns - values) / Var(returns): how much of the returns the
    values explain (1: all of it; 0: no more than their mean); None when there
    are none, or the returns don't vary."""
    spread = float(np.var(returns)) if returns else 0.0
    if not values or spread == 0 or math.isnan(spread):
        return None
    return 1.0 - float(np.var(np.array(returns) - np.array(values))) / spread
