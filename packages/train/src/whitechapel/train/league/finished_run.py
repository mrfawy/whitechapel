from dataclasses import dataclass


@dataclass(frozen=True)
class FinishedRun:
    """What a finished training run leaves on record: its name, its last
    checkpoint, its last evaluation's win rate and a random learner's."""

    run: str
    path: str
    lastRate: float
    randomRate: float
