from dataclasses import dataclass
from pathlib import Path

from whitechapel.train.run_evaluation import RunEvaluation


@dataclass
class TrainResult:
    """What a training run (train/train.py `run`) produced: its name, its
    checkpoint at the end, its own evaluations (None for a run without any: a
    league's, which the league judges itself) and its wall-clock time."""

    run: str
    last: Path
    evaluation: RunEvaluation | None = None
    seconds: float = 0.0
