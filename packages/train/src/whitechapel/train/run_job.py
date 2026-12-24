from dataclasses import dataclass
from pathlib import Path

from whitechapel.core.game import Game
from whitechapel.train.train_config import TrainConfig
from whitechapel.train.train_request import TrainRequest


@dataclass(frozen=True)
class RunJob:
    """A training run to do, in plain values, so a worker process can take it:
    the run's definition (its config, which names its opponents by spec and the
    start of its name) and where its checkpoints go."""

    config: TrainConfig
    checkpoints: Path

    def request(self, game: Game) -> TrainRequest:
        """The trainer's request for this run."""
        return TrainRequest(game=game, config=self.config, checkpoints=self.checkpoints)

    @property
    def tag(self) -> str:
        """The run's lines on a shared console start with this."""
        return f"[{self.config.runLabel} {self.config.side.value}] "
