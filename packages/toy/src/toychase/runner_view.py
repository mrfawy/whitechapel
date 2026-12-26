from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class RunnerView:
    """What the toy chase's runner knows: where both pieces stand, its home, and
    the clock (ToyEnv.clock)."""

    own: int
    other: int
    home: int
    clock: np.ndarray
