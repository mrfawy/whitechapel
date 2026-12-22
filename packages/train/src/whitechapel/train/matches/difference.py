from enum import Enum


class Difference(str, Enum):
    """How a candidate compares with an incumbent: beyond the noise either way,
    or level. Saved in the league's registry: a value never changes."""

    better = "better"
    level = "level"
    worse = "worse"
