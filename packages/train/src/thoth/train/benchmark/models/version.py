from datetime import datetime

from sqlalchemy.orm import Mapped, mapped_column

from thoth.train.benchmark.models.base import Base


class Version(Base):
    """A version of a benchmark's members: 0 its anchors, one more with each
    promotion, with what its candidates came from (a league's name, a study's
    job, when given). Its mix is solved once its members' matches are played,
    and fixed from then on (MixWeight)."""

    __tablename__ = "versions"

    number: Mapped[int] = mapped_column(primary_key=True, autoincrement=False)
    created: Mapped[datetime] = mapped_column(default=datetime.now)
    source: Mapped[str | None]
