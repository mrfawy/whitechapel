from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class RunEvaluation:
    """A training run's own evaluations (train/train.py, a run with `evalEpisodes`):
    its best evaluation's checkpoint and rate, a random learner's rate against
    the same opponent (the baseline), the rate that passes, the last
    evaluation's rate (the `last` checkpoint's), and every evaluation's
    (decisions, rate)."""

    best: Path
    bestRate: float
    randomRate: float
    passAt: float
    lastRate: float
    curve: tuple[tuple[int, float], ...] = ()

    @property
    def passed(self) -> bool:
        return self.bestRate >= self.passAt
