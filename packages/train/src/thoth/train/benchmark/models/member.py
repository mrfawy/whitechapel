from sqlalchemy import ForeignKey, UniqueConstraint
from sqlalchemy.orm import Mapped, mapped_column

from thoth.train.benchmark.models.base import Base


class Member(Base):
    """An agent of a benchmark's population (`side`, its side's value), by
    name (specName), from the version it joined, never leaving; a promoted
    one with its score against the mix it beat (an anchor: none)."""

    __tablename__ = "members"
    __table_args__ = (UniqueConstraint("side", "agent"),)

    id: Mapped[int] = mapped_column(primary_key=True)
    side: Mapped[str]
    agent: Mapped[str]
    version: Mapped[int] = mapped_column(ForeignKey("versions.number"))
    score: Mapped[float | None]
    variance: Mapped[float | None]
