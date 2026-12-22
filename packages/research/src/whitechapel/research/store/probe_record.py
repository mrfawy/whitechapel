from datetime import datetime

from sqlalchemy.orm import Mapped, mapped_column

from whitechapel.research.store.base import Base
from whitechapel.research.store.clock import utcNow


class ProbeRecord(Base):
    """A custom probe the crew made (contracts/custom_probe.py), and the unit it was made after."""

    __tablename__ = "probes"

    id: Mapped[int] = mapped_column(primary_key=True)
    at: Mapped[datetime] = mapped_column(default=utcNow)
    madeAfter: Mapped[str]  # the unit's label
    name: Mapped[str]
    path: Mapped[str]
    commit: Mapped[str]
    question: Mapped[str]
    finding: Mapped[str]
