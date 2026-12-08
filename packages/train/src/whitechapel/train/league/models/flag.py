from datetime import datetime

from sqlalchemy.orm import Mapped, mapped_column

from whitechapel.train.league.models.base import Base


class Flag(Base):
    """A milestone the league has passed, e.g. "bootstrapped"."""

    __tablename__ = "flags"

    key: Mapped[str] = mapped_column(primary_key=True)
    set: Mapped[datetime] = mapped_column(default=datetime.now)
