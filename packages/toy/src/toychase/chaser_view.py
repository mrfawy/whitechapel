from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class ChaserView:
    """What the toy chase's chaser knows: where both pieces stand, the runner's
    last nodes (newest first), and the clock (ToyEnv.clock); never the runner's home."""

    own: int
    other: int
    trail: tuple[int, ...]
    clock: np.ndarray
