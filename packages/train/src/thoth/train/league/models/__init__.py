"""The league's tables, one model per file."""

from thoth.train.league.models.base import Base
from thoth.train.league.models.benchmark_match import BenchmarkMatch
from thoth.train.league.models.best_response import BestResponse
from thoth.train.league.models.exploiter_verdict import ExploiterVerdict
from thoth.train.league.models.flag import Flag
from thoth.train.league.models.generation import Generation
from thoth.train.league.models.match import Match
from thoth.train.league.models.milestone import Milestone
from thoth.train.league.models.player import Player
from thoth.train.league.models.player_kind import PlayerKind
from thoth.train.league.models.role import Role
from thoth.train.league.models.start_mix import StartMix

__all__ = [
    "Base",
    "BenchmarkMatch",
    "BestResponse",
    "ExploiterVerdict",
    "Flag",
    "Generation",
    "Match",
    "Milestone",
    "Player",
    "PlayerKind",
    "Role",
    "StartMix",
]
