import json
from dataclasses import dataclass
from pathlib import Path

from whitechapel.agents.paths import portable
from whitechapel.train.evaluation import Evaluation
from whitechapel.train.selection.preparation_result import PreparationResult
from whitechapel.train.train_result import TrainResult
from whitechapel.train.win_record import WinRecord


@dataclass(frozen=True)
class CandidateResult:
    """A candidate's finished trial, kept in its selection's folder
    (candidates/<label>.json), so a resumed selection doesn't run it again:
    the run, the checkpoint it ended with, why it stopped, its minutes, every
    evaluation (each eval opponent apart) and its preparation, if it had one."""

    label: str
    run: str
    last: str
    stopped: str
    minutes: float
    evaluations: tuple[Evaluation, ...]
    preparation: PreparationResult | None = None

    def __post_init__(self):
        if not self.evaluations:
            raise ValueError(f"{self.label}'s run has no evaluation: a run evaluates its start at least")

    @classmethod
    def of(cls, label: str, result: TrainResult, preparation: PreparationResult | None) -> "CandidateResult":
        return cls(
            label,
            result.run,
            portable(result.last),
            result.stopped,
            result.seconds / 60,
            result.evaluations,
            preparation,
        )

    @property
    def final(self) -> WinRecord:
        """Its last evaluation, every eval opponent's games together: the network it ends with."""
        return self.evaluations[-1].total

    def save(self, path: Path) -> None:
        record = {
            "label": self.label,
            "run": self.run,
            "last": self.last,
            "stopped": self.stopped,
            "minutes": self.minutes,
            "evaluations": [evaluation.record() for evaluation in self.evaluations],
            "preparation": None if self.preparation is None else vars(self.preparation),
        }
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(record, indent=1) + "\n")

    @classmethod
    def load(cls, path: Path) -> "CandidateResult":
        record = json.loads(path.read_text())
        evaluations = tuple(Evaluation.fromRecord(evaluation) for evaluation in record.pop("evaluations"))
        prepared = record.pop("preparation")
        preparation = None if prepared is None else PreparationResult(**prepared)
        return cls(**record, evaluations=evaluations, preparation=preparation)
