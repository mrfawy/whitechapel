"""The league's tables, one model per file."""

from training.league.models.base import Base
from training.league.models.flag import Flag
from training.league.models.generation import Generation
from training.league.models.match import Match
from training.league.models.player import Player
from training.league.models.player_kind import PlayerKind

__all__ = ["Base", "Flag", "Generation", "Match", "Player", "PlayerKind"]
