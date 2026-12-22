from datetime import datetime

from sqlalchemy.orm import Mapped, mapped_column

from whitechapel.research.store.base import Base
from whitechapel.research.store.clock import utcNow


class LedgerEntry(Base):
    """One change the crew tried: its commit, the unit it was decided after, its
    hypothesis, what it expects, after how many units the crew means to judge
    it, its status (testing, then kept or discarded by the crew, or crashed) and
    the crew's reason; provisional when it rests on a question's default. Read before
    every decision, so no idea is tried twice."""

    __tablename__ = "ledger"

    id: Mapped[int] = mapped_column(primary_key=True)
    at: Mapped[datetime] = mapped_column(default=utcNow)
    commit: Mapped[str] = mapped_column(unique=True)
    decidedAfter: Mapped[str]  # the unit's label
    hypothesis: Mapped[str]
    expects: Mapped[str]
    judgedAfter: Mapped[int]
    status: Mapped[str] = mapped_column(default="testing")
    judgement: Mapped[str] = mapped_column(default="")  # why the crew kept or discarded it
    provisional: Mapped[bool] = mapped_column(default=False)
