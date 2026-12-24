from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

from whitechapel.train.evaluation import Evaluation

# what only training writes to TensorBoard (Tianshou's scalars): its policy's entropy, its critic's loss,
# its training games' returns
ENTROPY, CRITIC_LOSS, RETURNS = "update/ent_loss/mean", "update/vf_loss/mean", "training/returns_stat/mean"


@dataclass(frozen=True)
class TrainingCurves:
    """A training run's own record, early against late: its policy's entropy,
    its critic's loss and its training games' returns, each as the mean of the
    run's first and last quarter of updates (from TensorBoard, which only
    training writes them to); and its first and last evaluation's rate, by the
    run's own metric, from its record of its evaluations. None where the run
    logged nothing (a run that trained nothing, or evaluated nothing)."""

    entropy: tuple[float, float] | None
    criticLoss: tuple[float, float] | None
    returns: tuple[float, float] | None
    evaluations: tuple[float, float] | None

    @classmethod
    def read(cls, folder: Path, evaluations: Sequence[Evaluation]) -> "TrainingCurves":
        """The curves of the run logged in `folder` (its TensorBoard folder), and
        its evaluations (train/run_outputs.py `runEvaluations`) in their order."""
        rates = (evaluations[0].total.rate, evaluations[-1].total.rate) if evaluations else None
        if not folder.exists():
            return cls(None, None, None, rates)
        events = EventAccumulator(str(folder), size_guidance={"scalars": 0})
        events.Reload()
        tags = set(events.Tags()["scalars"])

        def values(tag: str) -> np.ndarray:
            return np.array([s.value for s in events.Scalars(tag)]) if tag in tags else np.zeros(0)

        return cls(_quarters(values(ENTROPY)), _quarters(values(CRITIC_LOSS)), _quarters(values(RETURNS)), rates)


def _quarters(values: np.ndarray) -> tuple[float, float] | None:
    """The means of the first and the last quarter (of the first and last value, with fewer than 4)."""
    if not len(values):
        return None
    quarter = max(1, len(values) // 4)
    return float(values[:quarter].mean()), float(values[-quarter:].mean())
