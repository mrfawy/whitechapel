import json
from datetime import datetime
from pathlib import Path
from typing import Any

from sqlalchemy import create_engine, select
from sqlalchemy.orm import Session

from whitechapel.research.contracts.answer import Answer
from whitechapel.research.contracts.change import Change
from whitechapel.research.contracts.custom_probe import CustomProbe
from whitechapel.research.contracts.ledger_line import LedgerLine
from whitechapel.research.contracts.message_kind import MessageKind
from whitechapel.research.contracts.question import Question
from whitechapel.research.contracts.unit import Unit
from whitechapel.research.contracts.unit_kind import UnitKind
from whitechapel.research.store.base import Base
from whitechapel.research.store.clock import utcNow
from whitechapel.research.store.ledger_entry import LedgerEntry
from whitechapel.research.store.message import Message
from whitechapel.research.store.probe_record import ProbeRecord
from whitechapel.research.store.question_record import QuestionRecord

STATUSES = ("testing", "kept", "discarded", "crashed")  # a change on the ledger


class StudyStore:
    """A study's store (doc/universal-trainer.md, "The study store"): the
    channel (every component's result, as the orchestrator recorded it), the
    ledger of changes tried, and the questions for the human. One sqlite file;
    every write one transaction. A context manager: `with StudyStore(path) as store:`."""

    def __init__(self, path: Path):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.engine = create_engine(f"sqlite:///{path}")
        Base.metadata.create_all(self.engine)
        self.session = Session(self.engine, expire_on_commit=False)

    def __enter__(self) -> "StudyStore":
        return self

    def __exit__(self, *exception) -> None:
        self.session.close()
        self.engine.dispose()

    # ---------- the channel ----------

    def post(self, kind: MessageKind, origin: str, unit: Unit, payload: dict[str, Any]) -> Message:
        """A component's result about `unit`, on the channel."""
        message = Message(
            kind=kind, origin=origin, league=unit.league, unit=unit.kind.value, number=unit.number,
            payload=json.dumps(payload),
        )  # fmt: skip
        self.session.add(message)
        self.session.commit()
        return message

    def messagesOf(self, unit: Unit) -> list[Message]:
        """The unit's messages, oldest first."""
        query = select(Message).where(
            Message.league == unit.league, Message.unit == unit.kind.value, Message.number == unit.number
        )
        return list(self.session.scalars(query.order_by(Message.id)))

    def latestUnit(self) -> Unit | None:
        """The unit the last message is about (None: an empty channel)."""
        last = self.session.scalars(select(Message).order_by(Message.id.desc()).limit(1)).first()
        return None if last is None else Unit(last.league, UnitKind(last.unit), last.number)

    @staticmethod
    def payloadOf(message: Message) -> dict[str, Any]:
        return json.loads(message.payload)

    # ---------- the ledger ----------

    def addChange(
        self, decidedAfter: Unit, change: Change, *, provisional: bool, before: dict[str, str] | None = None
    ) -> None:
        """A change the crew decided after `decidedAfter`, being tested; `before`:
        each population's deployment pick then, the player the change must beat."""
        entry = LedgerEntry(
            commit=change.commit, decidedAfter=decidedAfter.label, hypothesis=change.hypothesis,
            expects=change.expects, judgedAfter=change.judgedAfter, provisional=provisional,
            before=json.dumps(before or {}),
        )  # fmt: skip
        self.session.add(entry)
        self.session.commit()

    def setStatus(self, commit: str, status: str, judgement: str = "") -> None:
        """A change's status once judged (kept, discarded or crashed), and what judged it."""
        if status not in STATUSES:
            raise ValueError(f"a change's status is one of {', '.join(STATUSES)}, not {status!r}")
        entry = self.session.scalars(select(LedgerEntry).where(LedgerEntry.commit == commit)).first()
        if entry is None:
            raise ValueError(f"no change {commit} on the ledger")
        entry.status, entry.judgement = status, judgement
        self.session.commit()

    def ledger(self) -> list[LedgerLine]:
        """Every change tried, oldest first."""
        return [
            LedgerLine(
                e.commit, e.decidedAfter, e.hypothesis, e.expects, e.judgedAfter, e.status, e.provisional, e.judgement
            )
            for e in self.session.scalars(select(LedgerEntry).order_by(LedgerEntry.id))
        ]

    # ---------- the human's questions ----------

    def ask(self, askedAfter: Unit, questions: tuple[Question, ...]) -> None:
        for question in questions:
            self.session.add(QuestionRecord(askedAfter=askedAfter.label, text=question.text, default=question.default))
        self.session.commit()

    def questions(self, *, openOnly: bool = False) -> list[QuestionRecord]:
        """The questions asked, oldest first (only those still unanswered with `openOnly`)."""
        query = select(QuestionRecord).order_by(QuestionRecord.id)
        if openOnly:
            query = query.where(QuestionRecord.answer.is_(None))
        return list(self.session.scalars(query))

    def answer(self, questionId: int, text: str) -> None:
        """The human's answer to a question; ValueError for one that doesn't exist."""
        question = self.session.get(QuestionRecord, questionId)
        if question is None:
            raise ValueError(f"no question {questionId}")
        question.answer, question.answeredAt = text, utcNow()
        self.session.commit()

    def recordProbes(self, madeAfter: Unit, probes: tuple[CustomProbe, ...]) -> None:
        """The custom probes the crew made after `madeAfter`."""
        for p in probes:
            self.session.add(
                ProbeRecord(madeAfter=madeAfter.label, name=p.name, path=p.path, commit=p.commit,
                            question=p.question, finding=p.finding)
            )  # fmt: skip
        self.session.commit()

    def probes(self) -> list[ProbeRecord]:
        """Every custom probe made, oldest first."""
        return list(self.session.scalars(select(ProbeRecord).order_by(ProbeRecord.id)))

    def answers(self) -> list[Answer]:
        """Every answer given, oldest first."""
        return [Answer(q.id, q.answer) for q in self.questions() if q.answer is not None]

    def doneSince(self, since: datetime) -> int:
        """How many units finished training after `since` (a ledger entry's time)."""
        query = select(Message).where(Message.kind == MessageKind.unitDone, Message.at > since)
        return len(list(self.session.scalars(query)))

    def verdictsSince(self, since: datetime) -> list[dict[str, Any]]:
        """Every verdict posted after `since`, as their payloads' verdicts."""
        query = select(Message).where(Message.kind == MessageKind.verdict, Message.at > since)
        return [v for m in self.session.scalars(query) for v in json.loads(m.payload)["verdicts"]]

    def changesDue(self) -> list[LedgerEntry]:
        """The changes being tested whose units are all trained: due for judgement."""
        testing = self.session.scalars(select(LedgerEntry).where(LedgerEntry.status == "testing"))
        return [e for e in testing if self.doneSince(e.at) >= e.judgedAfter]
