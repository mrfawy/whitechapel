from dataclasses import dataclass


@dataclass(frozen=True)
class RecordedGame:
    """One recorded game's kept decisions: each observation (a nested dict of
    arrays), the teacher's label, and the return that followed it."""

    observations: list[dict]
    labels: list[int]
    returns: list[float]
