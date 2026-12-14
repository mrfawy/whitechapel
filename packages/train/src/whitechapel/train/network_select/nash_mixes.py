"""The meta-game's arithmetic: selection mixes, strengths and how far a mix moved."""

import numpy as np

from whitechapel.train.estimate import NOISE_Z


def smoothed(mix: np.ndarray, epsilon: float) -> np.ndarray:
    """`mix` with `epsilon` of it spread evenly: pure Nash mixes leave out
    candidates that haven't trained enough yet, and this keeps them drawn."""
    return (1.0 - epsilon) * mix + epsilon / len(mix)


def strengths(
    wins: np.ndarray, firstNash: np.ndarray, secondNash: np.ndarray, games: int
) -> tuple[tuple[np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray]]:
    """Each candidate's win rate against the other side's Nash mix, and the
    margin of that rate (NOISE_Z standard errors) from the games played: the first side's, then the
    second's (`wins[r, c]` is the first side's candidate r's rate against the
    second side's c, over `games` each)."""
    variance = wins * (1.0 - wins) / games
    return (
        (wins @ secondNash, NOISE_Z * np.sqrt(variance @ secondNash**2)),
        ((1.0 - wins).T @ firstNash, NOISE_Z * np.sqrt(variance.T @ firstNash**2)),
    )


def moved(before: np.ndarray, after: np.ndarray) -> float:
    """How far a mix moved: the total variation distance."""
    return 0.5 * float(np.abs(after - before).sum())
