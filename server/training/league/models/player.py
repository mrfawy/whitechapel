from datetime import datetime
from typing import Optional

from sqlalchemy import ForeignKey, UniqueConstraint
from sqlalchemy.orm import Mapped, mapped_column

from rl.common import Side
from training.league.models.base import Base
from training.league.models.player_kind import PlayerKind


class Player(Base):
    """A member of the league: a scripted bot or a network, with its rating."""

    __tablename__ = "players"
    __table_args__ = (UniqueConstraint("side", "name"),)  # "random" plays both sides

    id: Mapped[int] = mapped_column(primary_key=True)
    side: Mapped[Side]
    kind: Mapped[PlayerKind]
    name: Mapped[str]  # a bot's policy name, or the training run
    path: Mapped[Optional[str]]  # checkpoint (networks only)
    parentId: Mapped[Optional[int]] = mapped_column(ForeignKey("players.id"))  # trained from
    rating: Mapped[float]
    games: Mapped[int] = mapped_column(default=0)
    active: Mapped[bool] = mapped_column(default=True)  # False once pruned from the pool
    created: Mapped[datetime] = mapped_column(default=datetime.now)

    @property
    def spec(self) -> str:
        """What rl.policies.make takes: a bot name or a checkpoint path."""
        return self.path if self.kind == PlayerKind.network else self.name
