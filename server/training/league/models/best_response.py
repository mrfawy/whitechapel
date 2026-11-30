from datetime import datetime
from typing import Optional

from sqlalchemy import ForeignKey, UniqueConstraint
from sqlalchemy.orm import Mapped, mapped_column

from rl.side import Side
from training.league.models.base import Base
from training.league.models.role import Role


class BestResponse(Base):
    """One training run in a generation, for one side and role: where it
    started, the run, and the champion it added to the population."""

    __tablename__ = "best_responses"
    __table_args__ = (UniqueConstraint("generationId", "side", "role"),)

    id: Mapped[int] = mapped_column(primary_key=True)
    generationId: Mapped[int] = mapped_column(ForeignKey("generations.id"))
    side: Mapped[Side]
    role: Mapped[Role]
    parentId: Mapped[Optional[int]] = mapped_column(ForeignKey("players.id"))  # None: the plain network
    init: Mapped[str]  # the checkpoint training started from
    run: Mapped[Optional[str]]  # training run (TensorBoard name); None until it completes
    path: Mapped[Optional[str]]  # the run's last checkpoint: the champion
    trainRate: Mapped[Optional[float]]  # the champion's win rate against its opponents at the run's last evaluation
    randomRate: Mapped[Optional[float]]  # a random learner's win rate against the same mix
    championId: Mapped[Optional[int]] = mapped_column(ForeignKey("players.id"))  # set once it joined
    started: Mapped[datetime] = mapped_column(default=datetime.now)
    trained: Mapped[Optional[datetime]]
