from datetime import datetime

from sqlalchemy import ForeignKey, UniqueConstraint
from sqlalchemy.orm import Mapped, mapped_column

from whitechapel.train.league.models.base import Base
from whitechapel.train.league.models.player_kind import PlayerKind
from whitechapel.train.league.models.role import Role


class Player(Base):
    """A player of one of the league's populations (core/population.py): a
    scripted bot or a network.

    `rating` and `weight` come from the Nash equilibrium of the table of match
    results (doc/rl-review.md R6.3): `weight` is the player's probability in its
    population's equilibrium mix, `rating` its win rate against its opponents'
    mix (Nash averaging). Both are recomputed whenever the table changes."""

    __tablename__ = "players"
    __table_args__ = (UniqueConstraint("population", "name"),)  # "random" is in each population

    id: Mapped[int] = mapped_column(primary_key=True)
    population: Mapped[str]  # its population's name
    kind: Mapped[PlayerKind]
    name: Mapped[str]  # a bot's policy name, or the training run
    path: Mapped[str | None]  # checkpoint (networks only)
    parentId: Mapped[int | None] = mapped_column(ForeignKey("players.id"))  # trained from
    generation: Mapped[int | None]  # the generation that produced it (the pool: none)
    role: Mapped[Role | None]  # main, main exploiter or league exploiter (the pool: none)
    rating: Mapped[float] = mapped_column(default=0.0)
    weight: Mapped[float] = mapped_column(default=0.0)
    games: Mapped[int] = mapped_column(default=0)
    active: Mapped[bool] = mapped_column(default=True)  # False once pruned from the population
    created: Mapped[datetime] = mapped_column(default=datetime.now)

    @property
    def spec(self) -> str:
        """What agents.makePolicy takes: a bot name or a checkpoint path."""
        if self.kind == PlayerKind.bot:
            return self.name
        if self.path is None:
            raise ValueError(f"network {self.name} has no checkpoint")
        return self.path
