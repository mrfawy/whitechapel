from dataclasses import dataclass

from thoth.train.league.models import Role
from thoth.train.train_request import TrainRequest


@dataclass(frozen=True, kw_only=True)
class LeagueTrainRequest(TrainRequest):
    """A league's training run, and what it is for: the generation and the
    learner's role (the learner's side is the config's)."""

    generation: int
    role: Role
