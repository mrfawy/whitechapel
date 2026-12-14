from dataclasses import dataclass

from whitechapel.train import train
from whitechapel.train.league import matches
from whitechapel.train.league.league_train_request import LeagueTrainRequest
from whitechapel.train.league.match_player import MatchPlayer
from whitechapel.train.league.policy_maker import PolicyMaker
from whitechapel.train.trainer import Trainer


@dataclass(frozen=True)
class LeagueWorkers:
    """What does a league's work outside it: the trainer, the match player and
    the policy maker (agents.makePolicy for the game when None). The real ones
    by default; a test hands in fakes."""

    trainer: Trainer[LeagueTrainRequest] = train.run
    playMatches: MatchPlayer = matches.playJobs
    makePolicy: PolicyMaker | None = None
