from dataclasses import dataclass

from whitechapel.train import train
from whitechapel.train.matches.match_player import MatchPlayer
from whitechapel.train.matches.matches import playJobs
from whitechapel.train.train_request import TrainRequest
from whitechapel.train.trainer import Trainer


@dataclass(frozen=True)
class SelectionWorkers:
    """What does a network selection's work outside it: the trainer of the
    warm-up's imitate runs (SharedDemonstrations when None: one recording of a
    side's teacher for all its candidates), the trainer of its rounds (which
    makes each run's opponents from their specs) and the match player. The
    real ones by default; a test hands in fakes."""

    imitator: Trainer[TrainRequest] | None = None
    trainer: Trainer[TrainRequest] = train.run
    matches: MatchPlayer = playJobs
