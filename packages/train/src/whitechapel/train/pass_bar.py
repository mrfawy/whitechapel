from dataclasses import dataclass


@dataclass(frozen=True)
class PassBar:
    """What a training run is judged by: its metric, a random learner's rate of
    it against the same opponent (the baseline), and the rate that passes."""

    metric: str
    baseline: float
    passAt: float

    def passed(self, rate: float) -> bool:
        return rate >= self.passAt
