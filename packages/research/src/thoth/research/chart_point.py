from dataclasses import dataclass

from thoth.train.estimate import Estimate


@dataclass(frozen=True)
class ChartPoint:
    """An agent on a study's progress plot: the number of the job that made it
    (in the order the study's jobs ended, from 1; 0: not one of its jobs', as
    the anchors), its rating, and its name."""

    at: int
    rating: Estimate
    name: str
