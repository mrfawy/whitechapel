from dataclasses import dataclass

from whitechapel.train.json_record import JsonRecord


@dataclass(frozen=True)
class CopyRecord(JsonRecord):
    """A network's warm-up copy in a network selection: its size, how it plays next to
    its teacher (its imitate run's TrainResult), and what it cost."""

    network: str  # NetworkSpec.name
    weights: int  # the actor's and the critic's
    rate: float
    teacherRate: float
    agreement: float
    passed: bool
    minutes: float
