"""The meta-game's arithmetic: selection mixes, strengths and how far a mix moved."""

import numpy as np

from whitechapel.train.estimate import NOISE_Z


def smoothed(mix: np.ndarray, epsilon: float) -> np.ndarray:
    """`mix` with `epsilon` of it spread evenly: pure Nash mixes leave out
    candidates that haven't trained enough yet, and this keeps them drawn."""
    return (1.0 - epsilon) * mix + epsilon / len(mix)


def strengths(wins: np.ndarray, mix: np.ndarray, variance: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Each row's win rate against the columns played in `mix`, and the margin
    of that rate (NOISE_Z standard errors) from each cell's `variance` over its
    games (`wins[r, c]` is row r's rate against column c)."""
    return wins @ mix, NOISE_Z * np.sqrt(variance @ mix**2)


def moved(before: np.ndarray, after: np.ndarray) -> float:
    """How far a mix moved: the total variation distance."""
    return 0.5 * float(np.abs(after - before).sum())
