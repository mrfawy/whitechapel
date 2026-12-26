"""The toy chase's own observation, shared by both sides' representations:
{"cells": (nodes, 4), "globals": (2,)}. A cell's features (CellFeature): the
side's own piece, the other side's, home (the runner's only), the runner's
trail (the chaser's only); the globals are the clock (ToyEnv.clock)."""

import numpy as np
from gymnasium import spaces

from toychase.cell_feature import CellFeature
from toychase.toy_board import NODES

FEATURES = len(CellFeature)
CLOCK = 2  # the share of the rounds left, and the episode's length as a share of the full game's


def cellsSpace() -> spaces.Dict:
    return spaces.Dict(
        {
            "cells": spaces.Box(0, 1, (NODES, FEATURES), np.float32),
            "globals": spaces.Box(0, 1, (CLOCK,), np.float32),
        }
    )


def pieces(own: int, other: int) -> np.ndarray:
    """The cells with both pieces marked; the other features 0."""
    cells = np.zeros((NODES, FEATURES), np.float32)
    cells[own, CellFeature.own] = 1
    cells[other, CellFeature.other] = 1
    return cells
