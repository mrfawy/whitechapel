from dataclasses import dataclass
from pathlib import Path


@dataclass
class TrainResult:
    """What a training run (training/train.py `run`) produced."""

    run: str
    best: Path  # checkpoint with the best evaluation rate
    last: Path  # checkpoint at the end of the run
    bestRate: float  # the learner's best evaluation rate against the opponent
    randomRate: float  # a random learner's rate against the same opponent
    passAt: float  # the rate the run had to reach

    @property
    def passed(self) -> bool:
        return self.bestRate >= self.passAt
