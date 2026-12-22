from enum import Enum


class UnitKind(str, Enum):
    """A unit of training the trainer runs: one warm-up round, or one generation of a league."""

    warmupRound = "warmupRound"
    generation = "generation"
