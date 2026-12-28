from datetime import datetime

from sqlalchemy import ForeignKey, UniqueConstraint
from sqlalchemy.orm import Mapped, mapped_column

from thoth.train.league.models.base import Base
from thoth.train.league.models.player_kind import PlayerKind
from thoth.train.league.models.role import Role


class Player(Base):
    """A member of the league's population: a scripted bot or a network. A
    player never leaves the population, as in AlphaStar's league; its rating
    is fitted from the matches (league_ratings.py), not kept here."""

    __tablename__ = "players"
    __table_args__ = (UniqueConstraint("side", "name"),)  # "random" plays both sides

    id: Mapped[int] = mapped_column(primary_key=True)
    side: Mapped[str]  # its side's value (core.side.Side)
    kind: Mapped[PlayerKind]
    name: Mapped[str]  # a bot's policy name, or the training run
    path: Mapped[str | None]  # checkpoint (networks only)
    parentId: Mapped[int | None] = mapped_column(ForeignKey("players.id"))  # trained from
    generation: Mapped[int | None]  # the generation that produced it (the pool: none)
    role: Mapped[Role | None]  # main, main exploiter or league exploiter (the pool: none)
    games: Mapped[int] = mapped_column(default=0)
    created: Mapped[datetime] = mapped_column(default=datetime.now)

    @property
    def spec(self) -> str:
        """What agents.makePolicy takes: a bot name or a checkpoint path."""
        if self.kind == PlayerKind.bot:
            return self.name
        if self.path is None:
            raise ValueError(f"network {self.name} has no checkpoint")
        return self.path
