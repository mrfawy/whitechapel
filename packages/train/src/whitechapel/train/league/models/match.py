from datetime import datetime

from sqlalchemy import ForeignKey
from sqlalchemy.orm import Mapped, mapped_column

from whitechapel.train.league.models.base import Base


class Match(Base):
    """An evaluation match between a player of the game's first side and one of
    its second (`Game.sides`): real results only, so ratings can always be
    recomputed. `metricHits` counts the games that met the game's own metric
    (`Game.metrics` after "win"; 0 if it has none).

    The columns keep the names of the first game the league played (Jack, the
    police, arrests): the registries of running leagues have them."""

    __tablename__ = "matches"

    id: Mapped[int] = mapped_column(primary_key=True)
    firstId: Mapped[int] = mapped_column("jackId", ForeignKey("players.id"))
    secondId: Mapped[int] = mapped_column("policeId", ForeignKey("players.id"))
    games: Mapped[int]
    firstWins: Mapped[int] = mapped_column("jackWins")
    metricHits: Mapped[int] = mapped_column("arrests")
    seed: Mapped[int]
    created: Mapped[datetime] = mapped_column(default=datetime.now)
