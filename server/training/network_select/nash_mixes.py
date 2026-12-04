"""The meta-game's arithmetic: selection mixes, strengths and how far a mix moved."""

import numpy as np

from rl.side import Side

MARGIN = 1.96  # a 95% interval


def smoothed(mix: np.ndarray, epsilon: float) -> np.ndarray:
    """`mix` with `epsilon` of it spread evenly: pure Nash mixes leave out
    candidates that haven't trained enough yet, and this keeps them drawn."""
    return (1.0 - epsilon) * mix + epsilon / len(mix)


def strengths(
    wins: np.ndarray, jackNash: np.ndarray, policeNash: np.ndarray, games: int
) -> dict[Side, tuple[np.ndarray, np.ndarray]]:
    """Each candidate's win rate against the other side's Nash mix, and the
    95% margin of that rate from the games played (`wins[j, p]` is Jack j's
    rate against police p, over `games` each)."""
    variance = wins * (1.0 - wins) / games
    return {
        Side.jack: (wins @ policeNash, MARGIN * np.sqrt(variance @ policeNash**2)),
        Side.police: ((1.0 - wins).T @ jackNash, MARGIN * np.sqrt(variance.T @ jackNash**2)),
    }


def moved(before: np.ndarray, after: np.ndarray) -> float:
    """How far a mix moved: the total variation distance."""
    return 0.5 * float(np.abs(after - before).sum())
