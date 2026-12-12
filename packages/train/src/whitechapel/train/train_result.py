from dataclasses import dataclass
from pathlib import Path


@dataclass
class TrainResult:
    """What a training run (train/train.py `run`) produced."""

    run: str
    best: Path  # checkpoint with the best evaluation rate
    last: Path  # checkpoint at the end of the run
    bestRate: float  # the learner's best evaluation rate against the opponent
    randomRate: float  # a random learner's rate against the same opponent
    passAt: float  # the rate the run had to reach
    lastRate: float  # the learner's rate at the run's last evaluation (the `last` checkpoint)
    curve: tuple[tuple[int, float], ...] = ()  # every evaluation: (decisions, rate)
    seconds: float = 0.0  # the run's wall-clock time
    start: Path | None = None  # the network before any training (start.pt), for make train's end check

    @property
    def passed(self) -> bool:
        return self.bestRate >= self.passAt
