from dataclasses import dataclass

from whitechapel.agents.paths import portable
from whitechapel.train.json_record import JsonRecord
from whitechapel.train.train_result import TrainResult


@dataclass(frozen=True)
class PreparationResult(JsonRecord):
    """A candidate's finished preparation (a network selection's warm-up),
    kept in its selection's folder (preparations/<label>.json) and in its
    candidate's record: the run, the checkpoint its trial starts from (relative to
    the root, agents/paths.py, so a selection copied to another machine resumes there), its rate
    at its end, an imitation's teacher on the same games and how often it
    agrees with it, why it stopped and its minutes."""

    run: str
    last: str
    rate: float
    teacherRate: float | None
    agreement: float | None
    stopped: str
    minutes: float

    @classmethod
    def of(cls, result: TrainResult) -> "PreparationResult":
        return cls(
            result.run,
            portable(result.last),
            result.lastRate,
            result.teacherRate,
            result.agreement,
            result.stopped,
            result.seconds / 60,
        )
