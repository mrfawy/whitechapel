from dataclasses import dataclass
from pathlib import Path

from rl.policies import Policy
from training.train_config import TrainConfig


@dataclass(frozen=True, kw_only=True)
class TrainRequest:
    """A training run to do (training/train.py `run`): its config, the frozen
    opponent it trains against (any Policy, e.g. a mix), the start of its name
    (the run is named `<runPrefix>-<what it trains>-<time>`), and where its
    checkpoints go (<checkpoints>/<run>/; training/checkpoints by default)."""

    config: TrainConfig
    opponent: Policy
    runPrefix: str = ""
    checkpoints: Path | None = None
