from datetime import datetime

from sqlalchemy.orm import Mapped, mapped_column

from whitechapel.research.contracts.message_kind import MessageKind
from whitechapel.research.store.base import Base
from whitechapel.research.store.clock import utcNow


class Message(Base):
    """One message on the channel: a component's result, recorded by the
    orchestrator, about one unit of training (its league, kind and number).
    Rows are only added: the channel is the record and the resume point."""

    __tablename__ = "messages"

    id: Mapped[int] = mapped_column(primary_key=True)
    at: Mapped[datetime] = mapped_column(default=utcNow)
    kind: Mapped[MessageKind]
    origin: Mapped[str]  # the component whose result it records
    league: Mapped[str]
    unit: Mapped[str]  # a UnitKind's value
    number: Mapped[int]
    payload: Mapped[str]  # JSON (contracts/codec.py)
