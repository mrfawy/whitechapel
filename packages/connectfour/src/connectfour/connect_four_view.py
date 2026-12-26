from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class ConnectFourView:
    """What a seat of Connect Four knows: the whole board, from its point of
    view, as PettingZoo gives it: (6, 7, 2), plane 0 its own pieces, plane 1 the other's."""

    board: np.ndarray
