from sqlalchemy import ForeignKey
from sqlalchemy.orm import Mapped, mapped_column

from whitechapel.train.league.models.base import Base


class StartMix(Base):
    """A player's weight in its side's Nash mix at the start of a generation:
    the mix that generation's mains train against. Every active player has a
    row for each generation, zero weights included, so the league knows how
    long a player has been outside the mix (pruning) and what a new main was
    trained to beat (exploitability), doc/rl-review.md R6.3."""

    __tablename__ = "start_mixes"

    generationId: Mapped[int] = mapped_column(ForeignKey("generations.id"), primary_key=True)
    playerId: Mapped[int] = mapped_column(ForeignKey("players.id"), primary_key=True)
    weight: Mapped[float]
