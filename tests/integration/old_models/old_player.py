from datetime import datetime

from sqlalchemy import ForeignKey, UniqueConstraint
from sqlalchemy.orm import Mapped, mapped_column

from tests.integration.old_models.old_base import OldBase
from whitechapel.env.rl.side import Side
from whitechapel.train.league.models import PlayerKind, Role


class OldPlayer(OldBase):
    """A league player as the old model wrote it: its side an enum column."""

    __tablename__ = "players"
    __table_args__ = (UniqueConstraint("side", "name"),)

    id: Mapped[int] = mapped_column(primary_key=True)
    side: Mapped[Side]
    kind: Mapped[PlayerKind]
    name: Mapped[str]
    path: Mapped[str | None]
    parentId: Mapped[int | None] = mapped_column(ForeignKey("players.id"))
    generation: Mapped[int | None]
    role: Mapped[Role | None]
    rating: Mapped[float] = mapped_column(default=0.0)
    weight: Mapped[float] = mapped_column(default=0.0)
    games: Mapped[int] = mapped_column(default=0)
    active: Mapped[bool] = mapped_column(default=True)
    created: Mapped[datetime] = mapped_column(default=datetime.now)
