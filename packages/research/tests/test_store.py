"""The study store (research/store/): the channel, the ledger and the questions, and reading the next step."""

import json
from pathlib import Path

import pytest

from whitechapel.research.contracts.change import Change
from whitechapel.research.contracts.message_kind import MessageKind
from whitechapel.research.contracts.question import Question
from whitechapel.research.contracts.unit import Unit
from whitechapel.research.contracts.unit_kind import UnitKind
from whitechapel.research.step import Step
from whitechapel.research.store.study_store import StudyStore
from whitechapel.research.turn import nextStep

UNIT = Unit("l1", UnitKind.generation, 1)


@pytest.fixture
def store(tmp_path: Path):
    with StudyStore(tmp_path / "study.sqlite") as opened:
        yield opened


def test_the_channel_keeps_each_units_messages_in_order_and_knows_the_latest_unit(store):
    assert store.latestUnit() is None
    store.post(MessageKind.applied, "applier", UNIT, {"commit": "a"})
    store.post(MessageKind.unitDone, "trainer", UNIT, {})
    assert [m.kind for m in store.messagesOf(UNIT)] == [MessageKind.applied, MessageKind.unitDone]
    assert store.latestUnit() == UNIT and store.payloadOf(store.messagesOf(UNIT)[0]) == {"commit": "a"}


def test_a_change_is_tested_then_judged_and_only_by_a_known_status(store):
    store.addChange(UNIT, Change("c1", "h", "e", 1), provisional=False)
    assert [(line.commit, line.status) for line in store.ledger()] == [("c1", "testing")]
    assert store.changesDue() == []  # no unit trained since
    store.post(MessageKind.unitDone, "trainer", Unit("l1", UnitKind.generation, 2), {})
    assert [e.commit for e in store.changesDue()] == ["c1"]
    store.setStatus("c1", "kept")
    assert store.ledger()[0].status == "kept" and store.changesDue() == []
    with pytest.raises(ValueError, match="status"):
        store.setStatus("c1", "forgotten")


def test_questions_wait_until_the_human_answers(store):
    store.ask(UNIT, (Question("a bigger budget?", "keep it"),))
    [question] = store.questions(openOnly=True)
    store.answer(question.id, "yes, double it")
    assert store.questions(openOnly=True) == [] and [a.text for a in store.answers()] == ["yes, double it"]
    with pytest.raises(ValueError, match="no question"):
        store.answer(99, "?")


def post(store: StudyStore, kind: MessageKind, payload: dict | None = None) -> None:
    store.post(kind, "x", UNIT, payload or {})


def test_the_next_step_follows_from_the_units_last_messages(store):
    assert nextStep([]) == Step.start
    post(store, MessageKind.applied)
    assert nextStep(store.messagesOf(UNIT)) == Step.train
    post(store, MessageKind.unitDone)
    assert nextStep(store.messagesOf(UNIT)) == Step.assess
    post(store, MessageKind.verdict, {"verdicts": []})
    post(store, MessageKind.diagnosis, {"findings": [], "report": None})
    assert nextStep(store.messagesOf(UNIT)) == Step.decide
    post(store, MessageKind.decision, {"change": {"commit": "c"}})
    assert nextStep(store.messagesOf(UNIT)) == Step.gate
    post(store, MessageKind.gateResult, {"accepted": False})
    assert nextStep(store.messagesOf(UNIT)) == Step.decide
    post(store, MessageKind.gateResult, {"accepted": True})
    assert nextStep(store.messagesOf(UNIT)) == Step.report
    post(store, MessageKind.note, {"path": "n.txt"})
    assert nextStep(store.messagesOf(UNIT)) == Step.apply
    post(store, MessageKind.stopped, {"reason": "r", "retry": False})
    assert nextStep(store.messagesOf(UNIT)) == Step.stopped
    assert json.loads(store.messagesOf(UNIT)[-1].payload)["retry"] is False
