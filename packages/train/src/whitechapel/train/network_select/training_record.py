from dataclasses import dataclass

from whitechapel.train.json_record import JsonRecord


@dataclass(frozen=True)
class TrainingRecord(JsonRecord):
    """A candidate's training in one round: the decisions it trained, the run,
    the checkpoint it left and the minutes it took."""

    candidate: str
    round: int
    decisions: int
    run: str
    checkpoint: str
    minutes: float

    @property
    def decisionsPerSecond(self) -> float:
        return self.decisions / (60 * self.minutes) if self.minutes > 0 else 0.0
