from dataclasses import dataclass

from whitechapel.train import train
from whitechapel.train.imitation.imitator import Imitator
from whitechapel.train.matches.match_player import MatchPlayer
from whitechapel.train.matches.matches import playJobs
from whitechapel.train.train_request import TrainRequest
from whitechapel.train.trainer import Trainer


@dataclass(frozen=True)
class SelectionWorkers:
    """What does a network selection's work outside it: the imitator of the
    warm-up (SharedDemonstrations when None), the trainer (which makes each
    run's opponents from their specs) and the match player. The real ones by
    default; a test hands in fakes."""

    imitator: Imitator | None = None
    trainer: Trainer[TrainRequest] = train.run
    matches: MatchPlayer = playJobs
