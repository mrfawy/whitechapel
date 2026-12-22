from enum import Enum


class Difference(str, Enum):
    """How a candidate compares with an incumbent: beyond the noise either way, or level."""

    better = "better"
    level = "level"
    worse = "worse"
