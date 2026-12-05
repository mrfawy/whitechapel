from datetime import datetime

from sqlalchemy import ForeignKey
from sqlalchemy.orm import Mapped, mapped_column

from tests.integration.old_models.old_base import OldBase


class OldMatch(OldBase):
    """An evaluation match as the old model wrote it: Jack's and the police's columns."""

    __tablename__ = "matches"

    id: Mapped[int] = mapped_column(primary_key=True)
    jackId: Mapped[int] = mapped_column(ForeignKey("players.id"))
    policeId: Mapped[int] = mapped_column(ForeignKey("players.id"))
    games: Mapped[int]
    jackWins: Mapped[int]
    arrests: Mapped[int]
    seed: Mapped[int]
    created: Mapped[datetime] = mapped_column(default=datetime.now)
