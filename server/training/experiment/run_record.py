import json
from dataclasses import asdict, dataclass
from pathlib import Path


@dataclass(frozen=True)
class RunRecord:
    """One training run of an experiment: its evaluations along the way
    (curve: decisions, rate against the training opponent; the first is the
    copy's, before any training) and its last checkpoint's rate against each
    yardstick."""

    network: str  # NetworkSpec.name
    seed: int
    run: str
    curve: tuple[tuple[int, float], ...]
    yardsticks: dict[str, float]
    trainMinutes: float
    measureMinutes: float

    @property
    def start(self) -> float:
        return self.curve[0][1]

    @property
    def end(self) -> float:
        return self.curve[-1][1]

    @property
    def meanGain(self) -> float:
        """The later evaluations' mean over the start: how fast and how far it learned."""
        later = [rate for _, rate in self.curve[1:]]
        return sum(later) / len(later) - self.start if later else 0.0

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(asdict(self), indent=1) + "\n")

    @classmethod
    def load(cls, path: Path) -> "RunRecord":
        saved = json.loads(path.read_text())
        return cls(**{**saved, "curve": tuple((int(d), float(r)) for d, r in saved["curve"])})
