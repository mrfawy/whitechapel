from dataclasses import dataclass
from pathlib import Path

from whitechapel.core.game import Game
from whitechapel.train.opponents import Opponents
from whitechapel.train.train_config import TrainConfig


@dataclass(frozen=True, kw_only=True)
class TrainRequest:
    """A training run to do (train/train.py `run`): the game, its config, the frozen
    opponents it trains against (train/opponents.py, e.g. a mix), the start of its name
    (the run is named `<runPrefix>-<what it trains>-<time>`), and where its
    checkpoints go (<checkpoints>/<run>/; training/checkpoints by default)."""

    game: Game
    config: TrainConfig
    opponents: Opponents
    runPrefix: str = ""
    checkpoints: Path | None = None
