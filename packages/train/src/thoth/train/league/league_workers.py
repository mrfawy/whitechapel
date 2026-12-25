from dataclasses import dataclass

from thoth.train import train
from thoth.train.league.league_train_request import LeagueTrainRequest
from thoth.train.matches import matches
from thoth.train.matches.match_player import MatchPlayer
from thoth.train.policy_maker import PolicyMaker
from thoth.train.trainer import Trainer


@dataclass(frozen=True)
class LeagueWorkers:
    """What does a league's work outside it: the trainer, the match player and
    the policy maker (agents.makePolicy for the game when None). The real ones
    by default; a test hands in fakes."""

    trainer: Trainer[LeagueTrainRequest] = train.run
    playMatches: MatchPlayer = matches.playJobs
    makePolicy: PolicyMaker | None = None
