"""The league's tables, one model per file."""

from training.league.models.base import Base
from training.league.models.best_response import BestResponse
from training.league.models.exploiter_verdict import ExploiterVerdict
from training.league.models.flag import Flag
from training.league.models.generation import Generation
from training.league.models.match import Match
from training.league.models.player import Player
from training.league.models.player_kind import PlayerKind
from training.league.models.role import Role
from training.league.models.start_mix import StartMix

__all__ = [
    "Base",
    "BestResponse",
    "ExploiterVerdict",
    "Flag",
    "Generation",
    "Match",
    "Player",
    "PlayerKind",
    "Role",
    "StartMix",
]
