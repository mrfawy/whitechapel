import json
from dataclasses import asdict, dataclass
from pathlib import Path


@dataclass(frozen=True)
class CopyRecord:
    """A network's warm-up copy in a network selection: its size, how it plays next to
    its teacher (ImitationResult), and what it cost."""

    network: str  # NetworkSpec.name
    weights: int  # the actor's and the critic's
    rate: float
    teacherRate: float
    agreement: float
    passed: bool
    minutes: float

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(asdict(self), indent=1) + "\n")

    @classmethod
    def load(cls, path: Path) -> "CopyRecord":
        return cls(**json.loads(path.read_text()))
