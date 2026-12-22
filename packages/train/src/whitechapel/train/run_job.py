from dataclasses import dataclass
from pathlib import Path

from whitechapel.core.game import Game
from whitechapel.train.opponents import Opponents
from whitechapel.train.train_config import TrainConfig
from whitechapel.train.train_request import TrainRequest


@dataclass(frozen=True)
class RunJob:
    """A training run to do, in plain values, so a worker process can take it:
    the run's config, its opponents (its opponent population's players' specs,
    one drawn per game by weight), the start of its name and where its checkpoints go."""

    config: TrainConfig
    opponentSpecs: tuple[str, ...]
    weights: tuple[float, ...]
    runPrefix: str
    checkpoints: Path

    def request(self, game: Game, opponents: Opponents) -> TrainRequest:
        """The trainer's request for this run, against `opponents` (its specs made into one mix)."""
        return TrainRequest(
            game=game, config=self.config, opponents=opponents, runPrefix=self.runPrefix, checkpoints=self.checkpoints
        )

    @property
    def tag(self) -> str:
        """The run's lines on a shared console start with this."""
        return f"[{self.runPrefix} {self.config.population.name}] "
