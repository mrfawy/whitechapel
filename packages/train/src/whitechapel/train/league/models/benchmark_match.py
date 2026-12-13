from datetime import datetime

from sqlalchemy import ForeignKey
from sqlalchemy.orm import Mapped, mapped_column

from whitechapel.train.league.models.base import Base


class BenchmarkMatch(Base):
    """A match between a side's benchmark (`Game.benchmarkBot`: a bot that knows
    what its side can't, never a player) and a player of the other side. The
    report weighs these by the other side's Nash mix: the benchmark's win rate
    against it, the ceiling the side is measured against. `wins` are the
    benchmark's."""

    __tablename__ = "benchmark_matches"

    id: Mapped[int] = mapped_column(primary_key=True)
    side: Mapped[str]  # the benchmark's side, by value
    name: Mapped[str]  # the benchmark, by bot name
    opponentId: Mapped[int] = mapped_column(ForeignKey("players.id"))
    games: Mapped[int]
    wins: Mapped[int]
    seed: Mapped[int]
    created: Mapped[datetime] = mapped_column(default=datetime.now)
