from datetime import datetime
from typing import Optional

from sqlalchemy import ForeignKey, UniqueConstraint
from sqlalchemy.orm import Mapped, mapped_column

from rl.side import Side
from training.league.models.base import Base
from training.league.models.player_kind import PlayerKind
from training.league.models.role import Role


class Player(Base):
    """A member of the league's population: a scripted bot or a network.

    `rating` and `weight` come from the Nash equilibrium of the table of match
    results (doc/rl-review.md R6.3): `weight` is the player's probability in its
    side's equilibrium mix, `rating` its win rate against the other side's mix
    (Nash averaging). Both are recomputed whenever the table changes."""

    __tablename__ = "players"
    __table_args__ = (UniqueConstraint("side", "name"),)  # "random" plays both sides

    id: Mapped[int] = mapped_column(primary_key=True)
    side: Mapped[Side]
    kind: Mapped[PlayerKind]
    name: Mapped[str]  # a bot's policy name, or the training run
    path: Mapped[Optional[str]]  # checkpoint (networks only)
    parentId: Mapped[Optional[int]] = mapped_column(ForeignKey("players.id"))  # trained from
    generation: Mapped[Optional[int]]  # the generation that produced it (bots and imports: none)
    role: Mapped[Optional[Role]]  # main or exploiter (bots and imports: none)
    rating: Mapped[float] = mapped_column(default=0.0)
    weight: Mapped[float] = mapped_column(default=0.0)
    games: Mapped[int] = mapped_column(default=0)
    active: Mapped[bool] = mapped_column(default=True)  # False once pruned from the population
    created: Mapped[datetime] = mapped_column(default=datetime.now)

    @property
    def spec(self) -> str:
        """What rl.policies.make takes: a bot name or a checkpoint path."""
        return self.path if self.kind == PlayerKind.network else self.name
