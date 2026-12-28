from dataclasses import dataclass
from pathlib import Path

from thoth.train.evaluation import Evaluation
from thoth.train.seat_games import SeatGames


@dataclass(frozen=True)
class TrainResult:
    """What a training run (train/train.py `run`) produced, whatever its objective."""

    run: str
    best: Path  # checkpoint with the best evaluation rate
    last: Path  # checkpoint at the end of the run
    bestRate: float  # the learner's best evaluation rate against the eval opponents
    randomRate: float  # the side's random bot's rate on the same evaluation games
    lastRate: float  # the learner's rate at the run's last evaluation (the `last` checkpoint)
    evaluations: tuple[Evaluation, ...] = ()  # every evaluation, each eval opponent's record apart
    seconds: float = 0.0  # the run's wall-clock time
    stopped: str = ""  # why it ended: its budget spent, no progress, its rounds done
    teacherRate: float | None = None  # an imitation's teacher, on the same evaluation games
    agreement: float | None = None  # an imitation's: how often its likeliest move is the teacher's, held out
    lastGames: tuple[SeatGames, ...] = ()  # the last evaluation's games, each eval opponent's from each seat apart

    @property
    def curve(self) -> tuple[tuple[int, float], ...]:
        """Every evaluation's decisions and rate."""
        return tuple((evaluation.decisions, evaluation.total.rate) for evaluation in self.evaluations)
