"""The meta-game's arithmetic: selection mixes, strengths and how far a mix moved."""

import numpy as np

MARGIN = 1.96  # a 95% interval


def smoothed(mix: np.ndarray, epsilon: float) -> np.ndarray:
    """`mix` with `epsilon` of it spread evenly: pure Nash mixes leave out
    candidates that haven't trained enough yet, and this keeps them drawn."""
    return (1.0 - epsilon) * mix + epsilon / len(mix)


def strengths(
    wins: np.ndarray, firstNash: np.ndarray, secondNash: np.ndarray, games: int
) -> tuple[tuple[np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray]]:
    """Each candidate's win rate against the other side's Nash mix, and the
    95% margin of that rate from the games played: the first side's, then the
    second's (`wins[r, c]` is the first side's candidate r's rate against the
    second side's c, over `games` each)."""
    variance = wins * (1.0 - wins) / games
    return (
        (wins @ secondNash, MARGIN * np.sqrt(variance @ secondNash**2)),
        ((1.0 - wins).T @ firstNash, MARGIN * np.sqrt(variance.T @ firstNash**2)),
    )


def moved(before: np.ndarray, after: np.ndarray) -> float:
    """How far a mix moved: the total variation distance."""
    return 0.5 * float(np.abs(after - before).sum())
