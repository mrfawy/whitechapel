from dataclasses import dataclass


@dataclass(frozen=True)
class FinishedRun:
    """What a finished training run leaves on record: its name and its last checkpoint."""

    run: str
    path: str
