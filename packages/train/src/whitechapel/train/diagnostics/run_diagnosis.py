import json
from dataclasses import asdict, dataclass
from pathlib import Path

from whitechapel.train.diagnostics.policy_probe import PolicyProbe
from whitechapel.train.diagnostics.training_curves import TrainingCurves


@dataclass(frozen=True)
class RunDiagnosis:
    """What a league's training run did (doc/stalled-learning.md): its own
    record, early against late (TrainingCurves), and how its end network plays
    next to its start network (PolicyProbe). Saved beside the run's checkpoints
    (diagnosis.json), so a run is diagnosed once."""

    run: str
    population: str
    role: str
    generation: int
    curves: TrainingCurves
    probe: PolicyProbe

    def save(self, path: Path) -> None:
        path.write_text(json.dumps(asdict(self), indent=1) + "\n")

    @classmethod
    def load(cls, path: Path) -> "RunDiagnosis":
        record = json.loads(path.read_text())
        curves = {name: tuple(pair) if pair is not None else None for name, pair in record["curves"].items()}
        return cls(
            record["run"],
            record["population"],
            record["role"],
            record["generation"],
            TrainingCurves(**curves),
            PolicyProbe(**record["probe"]),
        )
