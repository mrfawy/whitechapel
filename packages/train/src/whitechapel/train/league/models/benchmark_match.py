from datetime import datetime

from sqlalchemy import ForeignKey
from sqlalchemy.orm import Mapped, mapped_column

from whitechapel.train.league.models.base import Base


class BenchmarkMatch(Base):
    """A match between a population's benchmark (its config's: measured against,
    never a player) and a player of its opponents. Weighed by any generation's
    Nash mix of the opponents, they give the benchmark's win rate against it:
    the upper line the population is measured against. `wins` are the
    benchmark's, a draw counting half; `name` is its spec (a policy name or a checkpoint)."""

    __tablename__ = "benchmark_matches"

    id: Mapped[int] = mapped_column(primary_key=True)
    population: Mapped[str]  # the benchmark's population
    name: Mapped[str]  # the benchmark, by bot name
    opponentId: Mapped[int] = mapped_column(ForeignKey("players.id"))
    games: Mapped[int]
    wins: Mapped[float]
    seed: Mapped[int]
    benchmarkFirst: Mapped[bool]  # the benchmark took the first seat (a symmetric game plays both)
    created: Mapped[datetime] = mapped_column(default=datetime.now)
