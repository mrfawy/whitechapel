"""The Nash equilibrium of a two-player zero-sum matrix game, by linear programming.

`wins[r, c]` is the first side's player r's win rate against the second side's
player c: the rows want it high, the columns want it low. Each side's
equilibrium mix is the solution of one small linear program (von Neumann's
minimax theorem); both give the same value, the rows' win rate when both sides
play their mix.
"""

import numpy as np
from numpy.typing import ArrayLike
from scipy.optimize import linprog


def solve(wins: ArrayLike) -> tuple[np.ndarray, np.ndarray, float]:
    """(the rows' mix, the columns' mix, the game's value, a win rate in [0, 1]:
    the solver's 0 can come out as -0)."""
    wins = np.asarray(wins, dtype=float)
    rows, value = _maximinMix(wins)
    columns, _ = _maximinMix(1.0 - wins.T)  # the columns maximise their own win rate
    return rows, columns, min(1.0, max(0.0, value))


def _maximinMix(payoff: np.ndarray) -> tuple[np.ndarray, float]:
    """The row player's mix x maximising v subject to (x · payoff)[c] >= v for every column c."""
    rows, cols = payoff.shape
    # variables: x_1..x_rows, v; linprog minimises, so minimise -v
    cost = np.zeros(rows + 1)
    cost[-1] = -1.0
    # v - x · payoff[:, c] <= 0 for every column c
    upper = np.hstack([-payoff.T, np.ones((cols, 1))])
    equal = np.hstack([np.ones((1, rows)), np.zeros((1, 1))])  # the mix sums to 1
    bounds = [(0, None)] * rows + [(None, None)]
    result = linprog(cost, A_ub=upper, b_ub=np.zeros(cols), A_eq=equal, b_eq=[1.0], bounds=bounds, method="highs")
    if not result.success:
        raise RuntimeError(f"no equilibrium found: {result.message}")
    mix = np.clip(result.x[:rows], 0.0, None)
    return mix / mix.sum(), float(result.x[-1])
