"""A benchmark's tables, one model per file."""

from thoth.train.benchmark.models.base import Base
from thoth.train.benchmark.models.measurement import Measurement
from thoth.train.benchmark.models.member import Member
from thoth.train.benchmark.models.mix_weight import MixWeight
from thoth.train.benchmark.models.played_match import PlayedMatch
from thoth.train.benchmark.models.version import Version

__all__ = ["Base", "Measurement", "Member", "MixWeight", "PlayedMatch", "Version"]
