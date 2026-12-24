import json
from dataclasses import dataclass
from pathlib import Path

from whitechapel.train.evaluation import Evaluation
from whitechapel.train.train_result import TrainResult
from whitechapel.train.win_record import WinRecord


@dataclass(frozen=True)
class CandidateResult:
    """A shaper's finished run, kept in its selection's folder
    (candidates/<shaper>.json), so a resumed selection doesn't run it again:
    the run, the checkpoint it ended with, why it stopped, its minutes and
    every evaluation, each eval opponent apart."""

    shaper: str
    run: str
    last: str
    stopped: str
    minutes: float
    evaluations: tuple[Evaluation, ...]

    def __post_init__(self):
        if not self.evaluations:
            raise ValueError(f"{self.shaper}'s run has no evaluation: a run evaluates its start at least")

    @classmethod
    def of(cls, shaper: str, result: TrainResult) -> "CandidateResult":
        return cls(shaper, result.run, str(result.last), result.stopped, result.seconds / 60, result.evaluations)

    @property
    def final(self) -> WinRecord:
        """Its last evaluation, every eval opponent's games together: the network it ends with."""
        return self.evaluations[-1].total

    def save(self, path: Path) -> None:
        record = {
            "shaper": self.shaper,
            "run": self.run,
            "last": self.last,
            "stopped": self.stopped,
            "minutes": self.minutes,
            "evaluations": [evaluation.record() for evaluation in self.evaluations],
        }
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(record, indent=1) + "\n")

    @classmethod
    def load(cls, path: Path) -> "CandidateResult":
        record = json.loads(path.read_text())
        evaluations = tuple(Evaluation.fromRecord(evaluation) for evaluation in record.pop("evaluations"))
        return cls(**record, evaluations=evaluations)
