from datetime import datetime

from sqlalchemy import ForeignKey, UniqueConstraint
from sqlalchemy.orm import Mapped, mapped_column

from whitechapel.train.league.models.base import Base
from whitechapel.train.league.models.role import Role


class BestResponse(Base):
    """One training run in a generation, for one side and role: where it
    started, the run, and the snapshot it added to the population (an
    exploiter's run may add none: its `ExploiterVerdict` says)."""

    __tablename__ = "best_responses"
    __table_args__ = (UniqueConstraint("generationId", "side", "role"),)

    id: Mapped[int] = mapped_column(primary_key=True)
    generationId: Mapped[int] = mapped_column(ForeignKey("generations.id"))
    side: Mapped[str]  # its side's value (core.side.Side)
    role: Mapped[Role]
    # the snapshot it continued from; None: the base network, or an exploiter's run that didn't join (see init)
    parentId: Mapped[int | None] = mapped_column(ForeignKey("players.id"))
    init: Mapped[str]  # the checkpoint training started from
    run: Mapped[str | None]  # training run (TensorBoard name); None until it completes
    path: Mapped[str | None]  # the run's last checkpoint: the champion
    lastRate: Mapped[float | None]  # the snapshot's win rate against its opponents at the run's last evaluation
    randomRate: Mapped[float | None]  # a random learner's win rate against the same mix
    championId: Mapped[int | None] = mapped_column(ForeignKey("players.id"))  # set once it joined
    started: Mapped[datetime] = mapped_column(default=datetime.now)
    trained: Mapped[datetime | None]
