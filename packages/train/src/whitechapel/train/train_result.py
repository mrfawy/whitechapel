from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class TrainResult:
    """What a training run (train/train.py `run`) produced, whatever its objective."""

    run: str
    best: Path  # checkpoint with the best evaluation rate
    last: Path  # checkpoint at the end of the run
    bestRate: float  # the learner's best evaluation rate against the eval opponents
    randomRate: float  # a random learner's rate against the same opponents
    lastRate: float  # the learner's rate at the run's last evaluation (the `last` checkpoint)
    curve: tuple[tuple[int, float], ...] = ()  # every evaluation: (decisions, rate)
    seconds: float = 0.0  # the run's wall-clock time
    stopped: str = ""  # why it ended: its budget spent, no progress, its rounds done
    teacherRate: float | None = None  # an imitation's teacher, on the same evaluation games
    agreement: float | None = None  # an imitation's: how often its likeliest move is the teacher's, held out
