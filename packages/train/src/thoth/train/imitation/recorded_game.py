from collections.abc import Iterator
from dataclasses import dataclass

import numpy as np

Leaf = tuple[str, ...]  # a key path into a nested observation

FLOAT16_MAX = 65_504.0


@dataclass(frozen=True)
class RecordedGame:
    """One recorded game's kept decisions, made where the game was played (a
    worker process): each part of the observations (a key path into the nested
    observation) stacked into one float16 array, one row per decision; the
    teacher's labels; and the return that followed each decision.

    float16 holds half of float32's memory, and the observations hold flags,
    shares and small counts, which it holds exactly enough. A game arrives as a
    few arrays, not an array per decision and part, so recording many games
    leaves no swarm of small arrays behind."""

    leaves: dict[Leaf, np.ndarray]
    labels: list[int]
    returns: list[float]

    @classmethod
    def of(cls, observations: list[dict], labels: list[int], returns: list[float]) -> "RecordedGame":
        rows: dict[Leaf, list[np.ndarray]] = {}
        for observation in observations:
            for leaf, array in leavesOf(observation):
                rows.setdefault(leaf, []).append(array)
        return cls({leaf: _float16(leaf, np.stack(arrays)) for leaf, arrays in rows.items()}, labels, returns)


def leavesOf(observation: dict, path: Leaf = ()) -> Iterator[tuple[Leaf, np.ndarray]]:
    """The arrays of a nested observation, each with its key path."""
    for key, value in observation.items():
        if isinstance(value, dict):
            yield from leavesOf(value, (*path, key))
        else:
            yield (*path, key), np.asarray(value)


def _float16(leaf: Leaf, array: np.ndarray) -> np.ndarray:
    if np.abs(array).max(initial=0.0) > FLOAT16_MAX:
        raise ValueError(f"observation {'/'.join(leaf)} holds values too large for float16")
    return array.astype(np.float16)
