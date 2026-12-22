"""The league's tables, one model per file."""

from whitechapel.train.league.models.base import Base
from whitechapel.train.league.models.benchmark_match import BenchmarkMatch
from whitechapel.train.league.models.best_response import BestResponse
from whitechapel.train.league.models.exploiter_verdict import ExploiterVerdict
from whitechapel.train.league.models.flag import Flag
from whitechapel.train.league.models.generation import Generation
from whitechapel.train.league.models.match import Match
from whitechapel.train.league.models.milestone import Milestone
from whitechapel.train.league.models.player import Player
from whitechapel.train.league.models.player_kind import PlayerKind
from whitechapel.train.league.models.pool_verdict import PoolVerdict
from whitechapel.train.league.models.role import Role
from whitechapel.train.league.models.run_opponent import RunOpponent
from whitechapel.train.league.models.start_mix import StartMix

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
    "PoolVerdict",
    "Role",
    "RunOpponent",
    "StartMix",
]
