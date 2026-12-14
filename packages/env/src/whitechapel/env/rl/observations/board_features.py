from collections.abc import Iterable

import numpy as np

from whitechapel.env.components.graph.board_loader import loadBoard
from whitechapel.env.components.graph.graph_facade import GraphFacade
from whitechapel.env.components.graph.jack_location import JackLocation


class BoardFeatures:
    """The board's own features, the same in every game: its sizes, the marked
    spots and crossings, and the spot-to-spot distances."""

    def __init__(self, gf: GraphFacade):
        self.spotCount = len(gf.spots())
        self.crossingCount = len(gf.crossings())
        self.red = self.spots(gf.redSpots())
        self.yellow = np.zeros(self.crossingCount, np.float32)
        self.yellow[[c.idx for c in gf.yellowCrossings()]] = 1
        board = loadBoard()
        self.distance = board.spotDistances.astype(np.float32) / board.longestPath  # path lengths, in [0, 1]

    def spots(self, locations: Iterable[JackLocation | None]) -> np.ndarray:
        """Per spot, 1 on these spots (None: none)."""
        vector = np.zeros(self.spotCount, np.float32)
        vector[[loc.idx for loc in locations if loc is not None]] = 1
        return vector


def oneHot(index: int, size: int) -> np.ndarray:
    """`size` zeros with a 1 at `index` (none for -1)."""
    vector = np.zeros(size, np.float32)
    if index >= 0:
        vector[index] = 1
    return vector
