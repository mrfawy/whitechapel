from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True, eq=False)
class Particles:
    """Imaginary Jacks, one per row: a value, a move or a filter makes new ones.

    location: (n,) current spot idx; visited: (n, spots) spots visited tonight;
    hideoutGuess: (n,) the hideout hypothesis steering each one's moves;
    logLikelihood: (n, spots) how likely its path so far is if the hideout were
    each spot; path: (n, moves + 1) its spots tonight, in order."""

    location: np.ndarray
    visited: np.ndarray
    hideoutGuess: np.ndarray
    logLikelihood: np.ndarray
    path: np.ndarray

    def __len__(self) -> int:
        return len(self.location)

    def take(self, rows: np.ndarray) -> "Particles":
        """These rows (indices or a mask), copied."""
        return Particles(
            self.location[rows],
            self.visited[rows],
            self.hideoutGuess[rows],
            self.logLikelihood[rows],
            self.path[rows],
        )
