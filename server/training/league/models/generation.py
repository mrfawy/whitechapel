from datetime import datetime
from typing import Optional

from sqlalchemy.orm import Mapped, mapped_column

from training.league.models.base import Base


class Generation(Base):
    """One league iteration: per side, the main trains and joins the population,
    then the exploiter trains against the other side's new main and joins too
    (each run a `BestResponse`)."""

    __tablename__ = "generations"

    id: Mapped[int] = mapped_column(primary_key=True)
    value: Mapped[Optional[float]]  # Jack's equilibrium win rate once the generation is done
    started: Mapped[datetime] = mapped_column(default=datetime.now)
    finished: Mapped[Optional[datetime]]  # None: still running, or interrupted
