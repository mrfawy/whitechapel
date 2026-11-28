from dataclasses import dataclass
from pathlib import Path


@dataclass
class TrainResult:
    """What a training run (training/train.py `run`) produced."""

    run: str
    best: Path  # checkpoint with the best evaluation rate
    last: Path  # checkpoint at the end of the run
    bestRate: float
    passed: bool
