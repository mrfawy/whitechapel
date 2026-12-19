from dataclasses import dataclass
from pathlib import Path

import numpy as np
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

# the run's scalars this reads (Tianshou's, and the run's own evaluations)
ENTROPY, CRITIC_LOSS, RETURNS, EVALUATIONS = (
    "update/ent_loss/mean",
    "update/vf_loss/mean",
    "training/returns_stat/mean",
    "eval/win_rate",
)


@dataclass(frozen=True)
class TrainingCurves:
    """A training run's own record, early against late: its policy's entropy,
    its critic's loss and its training games' returns, each as the mean of the
    run's first and last quarter of updates; and its first and last evaluation.
    None where the run logged nothing (a run that trained nothing)."""

    entropy: tuple[float, float] | None
    criticLoss: tuple[float, float] | None
    returns: tuple[float, float] | None
    evaluations: tuple[float, float] | None

    @classmethod
    def read(cls, folder: Path) -> "TrainingCurves":
        """The curves of the run logged in `folder` (its TensorBoard folder)."""
        if not folder.exists():
            return cls(None, None, None, None)
        events = EventAccumulator(str(folder), size_guidance={"scalars": 0})
        events.Reload()
        tags = set(events.Tags()["scalars"])

        def values(tag: str) -> np.ndarray:
            return np.array([s.value for s in events.Scalars(tag)]) if tag in tags else np.zeros(0)

        rates = values(EVALUATIONS)
        evaluations = (float(rates[0]), float(rates[-1])) if len(rates) else None
        return cls(_quarters(values(ENTROPY)), _quarters(values(CRITIC_LOSS)), _quarters(values(RETURNS)), evaluations)


def _quarters(values: np.ndarray) -> tuple[float, float] | None:
    """The means of the first and the last quarter (of the first and last value, with fewer than 4)."""
    if not len(values):
        return None
    quarter = max(1, len(values) // 4)
    return float(values[:quarter].mean()), float(values[-quarter:].mean())
