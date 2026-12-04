import json
from dataclasses import asdict, dataclass
from pathlib import Path


@dataclass(frozen=True)
class TrainingRecord:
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

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(asdict(self), indent=1) + "\n")

    @classmethod
    def load(cls, path: Path) -> "TrainingRecord":
        return cls(**json.loads(path.read_text()))
