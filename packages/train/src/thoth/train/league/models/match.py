from datetime import datetime

from sqlalchemy import ForeignKey
from sqlalchemy.orm import Mapped, mapped_column

from thoth.train.league.models.base import Base


class Match(Base):
    """An evaluation match between a player of the game's first side and one of
    its second (`Game.sides`; in a symmetric game, two players of its one
    population in these seats): real results only, so ratings can always be
    recomputed. `firstWins` counts a draw as half a win. `metricHits` counts
    the games that met the game's own metric (`Game.metrics` after "win"; 0 if
    it has none)."""

    __tablename__ = "matches"

    id: Mapped[int] = mapped_column(primary_key=True)
    firstId: Mapped[int] = mapped_column(ForeignKey("players.id"))
    secondId: Mapped[int] = mapped_column(ForeignKey("players.id"))
    games: Mapped[int]
    firstWins: Mapped[float]
    metricHits: Mapped[int]
    seed: Mapped[int]
    created: Mapped[datetime] = mapped_column(default=datetime.now)
