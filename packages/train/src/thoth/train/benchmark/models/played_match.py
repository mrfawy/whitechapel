from datetime import datetime

from sqlalchemy import ForeignKey
from sqlalchemy.orm import Mapped, mapped_column

from thoth.train.benchmark.models.base import Base


class PlayedMatch(Base):
    """A match the benchmark played: a player of a population against an
    opponent of its rival's (each by its side's value and its name), the
    player's wins (a draw counting half) and the games; a measurement's
    (`measurementId`) or the members' own (None)."""

    __tablename__ = "matches"

    id: Mapped[int] = mapped_column(primary_key=True)
    playerSide: Mapped[str]
    player: Mapped[str]
    opponentSide: Mapped[str]
    opponent: Mapped[str]
    wins: Mapped[float]
    games: Mapped[int]
    measurementId: Mapped[int | None] = mapped_column(ForeignKey("measurements.id"))
    created: Mapped[datetime] = mapped_column(default=datetime.now)
