import math
from collections.abc import Sequence

import numpy as np


def explainedShare(values: Sequence[float] | np.ndarray, returns: Sequence[float] | np.ndarray) -> float | None:
    """1 - Var(returns - values) / Var(returns): how much of the returns a critic's
    values explain (1: all; 0: no more than their mean; below 0: worse than it).
    None without returns, or when they don't vary (nothing to explain)."""
    spread = float(np.var(returns)) if len(returns) else 0.0
    if not len(values) or spread == 0 or math.isnan(spread):
        return None
    return 1.0 - float(np.var(np.asarray(returns) - np.asarray(values))) / spread
