from datetime import datetime

from sqlalchemy import ForeignKey
from sqlalchemy.orm import Mapped, mapped_column

from thoth.train.league.models.base import Base


class BenchmarkMatch(Base):
    """A match between a side's benchmark (its config's: measured against, never a
    player) and a player of the other side. Weighed by any generation's Nash mix
    of the other side, they give the benchmark's win rate against it: the upper
    line the side is measured against. `wins` are the benchmark's (a draw counting half); `name` is its
    spec (a policy name or a checkpoint)."""

    __tablename__ = "benchmark_matches"

    id: Mapped[int] = mapped_column(primary_key=True)
    side: Mapped[str]  # the benchmark's side, by value
    name: Mapped[str]  # the benchmark, by bot name
    opponentId: Mapped[int] = mapped_column(ForeignKey("players.id"))
    games: Mapped[int]
    wins: Mapped[float]
    seed: Mapped[int]
    created: Mapped[datetime] = mapped_column(default=datetime.now)
