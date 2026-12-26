from dataclasses import dataclass
from pathlib import Path

from thoth.core.game import Game
from thoth.train import paths
from thoth.train.matches import matches
from thoth.train.matches.match_player import MatchPlayer
from thoth.train.train_config import TrainConfig


@dataclass(frozen=True, kw_only=True)
class TrainRequest:
    """A training run to do (train/train.py `run`): the game, the run's
    definition (its config: its opponents and the start of its name too),
    where its checkpoints go (<checkpoints>/<run>/; training/checkpoints by
    default, or `folder` itself when given: a queued run's, named by its label,
    so another job can name its agent before it exists), and what plays its
    evaluations' matches (`playMatches`: the matches' playJobs, or a stand-in
    in tests)."""

    game: Game
    config: TrainConfig
    checkpoints: Path | None = None
    folder: Path | None = None
    playMatches: MatchPlayer = matches.playJobs

    def runFolder(self, runId: str) -> Path:
        """The folder the run `runId` writes its checkpoints to."""
        if self.folder is not None:
            return self.folder
        return (self.checkpoints or paths.CHECKPOINTS) / runId
