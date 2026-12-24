from dataclasses import dataclass
from pathlib import Path

from whitechapel.core.game import Game
from whitechapel.train.train_config import TrainConfig


@dataclass(frozen=True, kw_only=True)
class TrainRequest:
    """A training run to do (train/train.py `run`): the game, the run's
    definition (its config: its opponents and the start of its name too), and
    where its checkpoints go (<checkpoints>/<run>/; training/checkpoints by
    default)."""

    game: Game
    config: TrainConfig
    checkpoints: Path | None = None
