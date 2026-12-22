from sqlalchemy import ForeignKey
from sqlalchemy.orm import Mapped, mapped_column

from whitechapel.train.league.models.base import Base


class RunOpponent(Base):
    """One of a training run's opponents (a `BestResponse`'s) and its share of
    the run's games: the mix it trained against, kept so its verdict plays the
    same opponents whenever it is made."""

    __tablename__ = "run_opponents"

    responseId: Mapped[int] = mapped_column(ForeignKey("best_responses.id"), primary_key=True)
    playerId: Mapped[int] = mapped_column(ForeignKey("players.id"), primary_key=True)
    weight: Mapped[float]
