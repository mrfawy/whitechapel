from dataclasses import dataclass

from whitechapel.train.league.models import Role
from whitechapel.train.train_request import TrainRequest


@dataclass(frozen=True, kw_only=True)
class LeagueTrainRequest(TrainRequest):
    """A league's training run, and what it is for: the generation and the
    learner's role (the learner's side is the config's)."""

    generation: int
    role: Role
