from datetime import datetime

from sqlalchemy.orm import Mapped, mapped_column

from whitechapel.train.league.models.base import Base


class Generation(Base):
    """One league iteration (doc/rl-review.md R6.3): per side, the main trains
    and joins the population, then the main exploiter trains against the other
    side's new main, then the league exploiter against the other side's Nash
    mix (each run a `BestResponse`)."""

    __tablename__ = "generations"

    id: Mapped[int] = mapped_column(primary_key=True)
    value: Mapped[float | None]  # the first side's equilibrium win rate once the generation is done
    started: Mapped[datetime] = mapped_column(default=datetime.now)
    finished: Mapped[datetime | None]  # None: still running, or interrupted
