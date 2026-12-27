from datetime import datetime

from sqlalchemy import ForeignKey, UniqueConstraint
from sqlalchemy.orm import Mapped, mapped_column

from thoth.train.benchmark.models.base import Base


class Measurement(Base):
    """An agent (by name, specName) measured as `side` against a version's
    mix, once: its games are its matches (PlayedMatch), one per member of weight."""

    __tablename__ = "measurements"
    __table_args__ = (UniqueConstraint("side", "agent", "version"),)

    id: Mapped[int] = mapped_column(primary_key=True)
    side: Mapped[str]
    agent: Mapped[str]
    version: Mapped[int] = mapped_column(ForeignKey("versions.number"))
    created: Mapped[datetime] = mapped_column(default=datetime.now)
