from enum import Enum


class Trend(str, Enum):
    """The crew's judgement over the last units: still learning, or stalled."""

    learning = "learning"
    stalled = "stalled"
