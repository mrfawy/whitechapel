from datetime import datetime

from sqlalchemy.orm import Mapped, mapped_column

from whitechapel.train.league.models.base import Base


class Generation(Base):
    """One league iteration (doc/rl-review.md R6.3): per population, the main
    trains and joins the league, then the main exploiter trains against its
    opponents' new main, then the league exploiter against its opponents' Nash
    mix (each run a `BestResponse`). In a symmetric game the opponents are the
    population itself."""

    __tablename__ = "generations"

    id: Mapped[int] = mapped_column(primary_key=True)
    value: Mapped[float | None]  # the first population's equilibrium win rate once the generation is done
    started: Mapped[datetime] = mapped_column(default=datetime.now)
    finished: Mapped[datetime | None]  # None: still running, or interrupted
