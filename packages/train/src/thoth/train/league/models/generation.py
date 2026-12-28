from datetime import datetime

from sqlalchemy.orm import Mapped, mapped_column

from thoth.train.league.models.base import Base


class Generation(Base):
    """One league iteration: per side, the main trains
    and joins the population, then the main exploiter trains against the other
    side's new main, then the league exploiter against the other side's
    players (each run a `BestResponse`)."""

    __tablename__ = "generations"

    id: Mapped[int] = mapped_column(primary_key=True)
    started: Mapped[datetime] = mapped_column(default=datetime.now)
    finished: Mapped[datetime | None]  # None: still running, or interrupted
