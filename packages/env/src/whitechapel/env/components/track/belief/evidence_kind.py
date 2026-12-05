from enum import Enum


class EvidenceKind(Enum):
    """What a police action revealed about a spot."""

    CLUE = "clue"  # Jack has visited the spot tonight, so far
    EMPTY = "empty"  # Jack hasn't visited the spot tonight, so far
    ARREST_FAILED = "arrest_failed"  # Jack isn't on the spot now
