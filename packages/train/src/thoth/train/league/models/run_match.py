from sqlalchemy import ForeignKey
from sqlalchemy.orm import Mapped, mapped_column

from thoth.train.league.models.base import Base


class RunMatch(Base):
    """A run's last evaluation games against one of its opponents from one
    seat: the games its snapshot played, kept with the run until the snapshot
    joins, when they become its matches (the table fills with the games
    training plays, as AlphaStar's does). `learnerFirst`: the learner played
    the game's first side; `firstWins` are that side's (a draw counting half)."""

    __tablename__ = "run_matches"

    id: Mapped[int] = mapped_column(primary_key=True)
    responseId: Mapped[int] = mapped_column(ForeignKey("best_responses.id"))
    opponentId: Mapped[int] = mapped_column(ForeignKey("players.id"))
    learnerFirst: Mapped[bool]
    games: Mapped[int]
    firstWins: Mapped[float]
    metricHits: Mapped[int]
    seed: Mapped[int]
