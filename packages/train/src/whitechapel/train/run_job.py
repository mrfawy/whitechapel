from dataclasses import dataclass
from pathlib import Path

from whitechapel.core.game import Game
from whitechapel.core.policy import Policy
from whitechapel.train.train_config import TrainConfig
from whitechapel.train.train_request import TrainRequest


@dataclass(frozen=True)
class RunJob:
    """A training run to do, in plain values, so a worker process can take it:
    the run's config, its opponents (the other side's players' specs, one drawn
    per game by weight), the start of its name and where its checkpoints go."""

    config: TrainConfig
    opponentSpecs: tuple[str, ...]
    weights: tuple[float, ...]
    runPrefix: str
    checkpoints: Path

    def request(self, game: Game, opponent: Policy) -> TrainRequest:
        """The trainer's request for this run, against `opponent` (its specs made into one policy)."""
        return TrainRequest(
            game=game, config=self.config, opponent=opponent, runPrefix=self.runPrefix, checkpoints=self.checkpoints
        )

    @property
    def tag(self) -> str:
        """The run's lines on a shared console start with this."""
        return f"[{self.runPrefix} {self.config.side.value}] "
