from sqlalchemy import ForeignKey
from sqlalchemy.orm import Mapped, mapped_column

from thoth.train.benchmark.models.base import Base


class MixWeight(Base):
    """A member's weight in its population's mix (`side`, its side's value) at a version."""

    __tablename__ = "mix_weights"

    id: Mapped[int] = mapped_column(primary_key=True)
    version: Mapped[int] = mapped_column(ForeignKey("versions.number"))
    side: Mapped[str]
    agent: Mapped[str]
    weight: Mapped[float]
