from datetime import datetime

from sqlalchemy import ForeignKey
from sqlalchemy.orm import Mapped, mapped_column

from training.league.models.base import Base


class Match(Base):
    """An evaluation match: real results only, so ratings can always be recomputed."""

    __tablename__ = "matches"

    id: Mapped[int] = mapped_column(primary_key=True)
    jackId: Mapped[int] = mapped_column(ForeignKey("players.id"))
    policeId: Mapped[int] = mapped_column(ForeignKey("players.id"))
    games: Mapped[int]
    jackWins: Mapped[int]
    arrests: Mapped[int]
    seed: Mapped[int]
    created: Mapped[datetime] = mapped_column(default=datetime.now)
