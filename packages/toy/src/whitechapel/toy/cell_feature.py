from enum import IntEnum


class CellFeature(IntEnum):
    """A cell's columns in the toy game's observation."""

    own = 0  # the side's own piece
    other = 1  # the other side's piece
    home = 2  # the runner's home: the runner's observation only
    trail = 3  # the runner's last nodes, fading with age: the chaser's only
