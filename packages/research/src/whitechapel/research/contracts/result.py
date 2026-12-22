from enum import Enum


class Result(str, Enum):
    """A verdict on a population: better, level or worse than its best so far, beyond noise."""

    better = "better"
    level = "level"
    worse = "worse"
