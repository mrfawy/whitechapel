from datetime import datetime
from typing import Optional

from sqlalchemy import ForeignKey
from sqlalchemy.orm import Mapped, mapped_column

from rl.side import Side
from training.league.models.base import Base


class Generation(Base):
    """One learner's turn: where it started, its training run, and the verdict."""

    __tablename__ = "generations"

    id: Mapped[int] = mapped_column(primary_key=True)
    side: Mapped[Side]  # the learner's side
    parentId: Mapped[int] = mapped_column(ForeignKey("players.id"))  # where training started
    candidateId: Mapped[Optional[int]] = mapped_column(ForeignKey("players.id"))  # the trained network
    run: Mapped[Optional[str]]  # training run (TensorBoard name); None until it completes
    trainRate: Mapped[Optional[float]]  # best win rate against the mix
    randomRate: Mapped[Optional[float]]  # a random learner's win rate against the same mix
    accepted: Mapped[Optional[bool]]  # joined the pool
    started: Mapped[datetime] = mapped_column(default=datetime.now)
    finished: Mapped[Optional[datetime]]  # None: interrupted
