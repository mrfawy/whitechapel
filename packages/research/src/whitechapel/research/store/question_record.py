from datetime import datetime

from sqlalchemy.orm import Mapped, mapped_column

from whitechapel.research.store.base import Base
from whitechapel.research.store.clock import utcNow


class QuestionRecord(Base):
    """A question for the human: what it asks, what happens without an answer,
    the unit it was asked after, and the answer once given (None till then)."""

    __tablename__ = "questions"

    id: Mapped[int] = mapped_column(primary_key=True)
    at: Mapped[datetime] = mapped_column(default=utcNow)
    askedAfter: Mapped[str]  # the unit's label
    text: Mapped[str]
    default: Mapped[str]
    answer: Mapped[str | None] = mapped_column(default=None)
    answeredAt: Mapped[datetime | None] = mapped_column(default=None)
