from datetime import datetime

from sqlalchemy import ForeignKey
from sqlalchemy.orm import Mapped, mapped_column

from whitechapel.train.league.models.base import Base


class Match(Base):
    """An evaluation match: `firstId` played the game's first seat, `secondId`
    its second (`Game.sides`); in a symmetric game two players of the same
    population meet once from each seat. Real results only, so ratings can always
    be recomputed. `firstWins` are the first seat's, a draw counting half;
    `metricHits` counts the games that met the game's own metric (`Game.metrics`
    after "win"; 0 if it has none)."""

    __tablename__ = "matches"

    id: Mapped[int] = mapped_column(primary_key=True)
    firstId: Mapped[int] = mapped_column(ForeignKey("players.id"))
    secondId: Mapped[int] = mapped_column(ForeignKey("players.id"))
    games: Mapped[int]
    firstWins: Mapped[float]
    metricHits: Mapped[int]
    seed: Mapped[int]
    created: Mapped[datetime] = mapped_column(default=datetime.now)
