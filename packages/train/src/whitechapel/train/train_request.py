from dataclasses import dataclass
from pathlib import Path

from whitechapel.core.game import Game
from whitechapel.train.imitation.demonstrations import Demonstrations
from whitechapel.train.matches import matches
from whitechapel.train.matches.match_player import MatchPlayer
from whitechapel.train.train_config import TrainConfig


@dataclass(frozen=True, kw_only=True)
class TrainRequest:
    """A training run to do (train/train.py `run`): the game, the run's
    definition (its config: its opponents and the start of its name too),
    where its checkpoints go (<checkpoints>/<run>/; training/checkpoints by
    default), an imitation's round 1 when the caller has recorded it
    already (`demonstrations`: SharedDemonstrations, one recording for every
    network that copies the same teacher; None: the run records its own), and
    what plays its evaluations' matches (`playMatches`: the matches' playJobs,
    or a stand-in in tests)."""

    game: Game
    config: TrainConfig
    checkpoints: Path | None = None
    demonstrations: Demonstrations | None = None
    playMatches: MatchPlayer = matches.playJobs
