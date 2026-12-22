"""The orchestrator (research/orchestrator.py): each turn's fixed steps, its safe defaults, and the human."""

from dataclasses import replace
from pathlib import Path

import pytest

from packages.research.tests.fakes import HEAD, Parts
from whitechapel.research.agent.agent_error import AgentError
from whitechapel.research.contracts.change import Change
from whitechapel.research.contracts.custom_probe import CustomProbe
from whitechapel.research.contracts.decision import Decision
from whitechapel.research.contracts.message_kind import MessageKind
from whitechapel.research.contracts.question import Question
from whitechapel.research.contracts.settled_change import SettledChange
from whitechapel.research.contracts.trainer_state import TrainerState
from whitechapel.research.contracts.trainer_status import TrainerStatus
from whitechapel.research.contracts.trend import Trend
from whitechapel.research.contracts.unit import Unit
from whitechapel.research.contracts.unit_kind import UnitKind
from whitechapel.research.contracts.verdict import Verdict
from whitechapel.research.orchestrator import Orchestrator
from whitechapel.research.research_config import ResearchConfig
from whitechapel.research.step import Step
from whitechapel.research.store.study_store import StudyStore

FIRST = Unit("l1", UnitKind.generation, 1)
SECOND = Unit("l1", UnitKind.generation, 2)


@pytest.fixture
def store(tmp_path: Path):
    with StudyStore(tmp_path / "study.sqlite") as opened:
        yield opened


def loop(store: StudyStore, parts: Parts, **config) -> Orchestrator:
    return Orchestrator(ResearchConfig(league="l1", **config), store, parts.components())


def kinds(store: StudyStore, unit: Unit) -> list[MessageKind]:
    return [m.kind for m in store.messagesOf(unit)]


def carryOn(nextUnit: Unit = SECOND, change: Change | None = None, questions=()) -> Decision:
    return Decision(Trend.learning, nextUnit, change, tuple(questions))


def test_an_empty_study_starts_its_first_unit_at_the_branchs_head(store, tmp_path):
    parts = Parts.made(tmp_path)
    assert loop(store, parts).step() == Step.start
    assert parts.trainer.started == [(FIRST, HEAD)] and kinds(store, FIRST) == [MessageKind.applied]


def test_a_study_with_a_warm_up_starts_with_its_first_round(store, tmp_path):
    parts = Parts.made(tmp_path)
    loop(store, parts, curriculum="w").step()
    assert parts.trainer.started == [(Unit("l1", UnitKind.warmupRound, 1), HEAD)]


def test_a_running_unit_is_polled_and_waited_for(store, tmp_path):
    parts = Parts.made(tmp_path)
    parts.trainer.statuses = [TrainerStatus(TrainerState.running), TrainerStatus(TrainerState.done)]
    orchestrator = loop(store, parts, pollMinutes=2)
    orchestrator.run(steps=3)
    assert parts.waits.seconds == [120.0] and kinds(store, FIRST)[-1] == MessageKind.unitDone


def test_a_unit_unchanged_goes_through_every_step_to_the_next_unit(store, tmp_path):
    parts = Parts.made(tmp_path)
    parts.crew.decisions = [carryOn()]
    steps = [loop(store, parts).step() for _ in range(6)]
    assert steps == [Step.start, Step.train, Step.assess, Step.decide, Step.report, Step.apply]
    assert kinds(store, FIRST) == [
        MessageKind.applied, MessageKind.unitDone, MessageKind.verdict, MessageKind.decision, MessageKind.note,
    ]  # fmt: skip
    assert parts.trainer.started[-1] == (SECOND, HEAD) and parts.gate.checked == [] and store.ledger() == []
    briefing = parts.crew.briefings[0]
    assert briefing.unit == FIRST and briefing.verdicts == parts.evaluator.verdicts and briefing.rejected is None


def test_a_change_passes_the_gate_and_the_next_unit_runs_at_its_commit(store, tmp_path):
    parts = Parts.made(tmp_path)
    parts.crew.decisions = [carryOn(change=Change("c1", "follows noise", "runs end higher", 2))]
    loop(store, parts).run(steps=7)
    assert parts.gate.checked == ["c1"] and parts.trainer.started[-1] == (SECOND, "c1")
    [line] = store.ledger()
    assert (line.commit, line.status, line.decidedAfter, line.provisional) == ("c1", "testing", FIRST.label, False)


def test_a_rejected_change_goes_back_to_the_crew_with_the_gates_reason(store, tmp_path):
    parts = Parts.made(tmp_path)
    parts.gate.rejects = {"bad": "the potential isn't 0 at the end of the game"}
    parts.crew.decisions = [carryOn(change=Change("bad", "h", "e", 1)), carryOn(change=Change("good", "h", "e", 1))]
    loop(store, parts).run(steps=9)
    assert parts.crew.briefings[1].rejected is not None
    assert parts.crew.briefings[1].rejected.reason == "the potential isn't 0 at the end of the game"
    assert parts.trainer.started[-1] == (SECOND, "good")
    assert [(line.commit, line.status) for line in store.ledger()] == [("bad", "discarded"), ("good", "testing")]


def test_a_crew_that_breaks_its_contract_twice_gets_the_safe_default(store, tmp_path):
    parts = Parts.made(tmp_path)
    parts.crew.decisions = [AgentError("past its deadline"), AgentError("no JSON")]
    loop(store, parts).run(steps=6)
    decision = [m for m in store.messagesOf(FIRST) if m.kind == MessageKind.decision][0]
    assert decision.origin == "orchestrator" and parts.trainer.started[-1] == (SECOND, HEAD)


def test_the_warm_ups_default_runs_another_round_while_it_gains_then_the_first_generation(store, tmp_path):
    parts = Parts.made(tmp_path)
    parts.evaluator.verdicts = (Verdict.judged("player", 0.7, 0.5, 0.05),)
    parts.crew.decisions = [AgentError("silent")] * 4
    orchestrator = loop(store, parts, curriculum="w", warmUpRounds=2)
    orchestrator.run(steps=6)
    assert parts.trainer.started[-1][0] == Unit("l1", UnitKind.warmupRound, 2)
    orchestrator.run(steps=5)
    assert parts.trainer.started[-1][0] == Unit("l1", UnitKind.generation, 1)  # the rounds' cap


def test_a_failed_unit_stops_the_line_and_runs_again_once_the_human_answers(store, tmp_path):
    parts = Parts.made(tmp_path)
    parts.trainer.statuses = [TrainerStatus(TrainerState.failed, "out of memory")]
    orchestrator = loop(store, parts)
    orchestrator.run(steps=3)
    [question] = store.questions(openOnly=True)
    assert "out of memory" in question.text and kinds(store, FIRST)[-1] == MessageKind.stopped
    assert orchestrator.step() == Step.stopped and parts.waits.seconds  # waits for the answer
    store.answer(question.id, "fixed the memory, run it again")
    orchestrator.step()
    assert parts.trainer.started == [(FIRST, HEAD), (FIRST, HEAD)]


def test_questions_are_queued_and_their_change_is_provisional(store, tmp_path):
    parts = Parts.made(tmp_path)
    ask = Question("raise the budget?", "keep it; ask again later")
    parts.crew.decisions = [carryOn(change=Change("c1", "h", "e", 1), questions=[ask])]
    loop(store, parts).run(steps=5)
    assert [q.text for q in store.questions(openOnly=True)] == ["raise the budget?"]
    assert store.ledger()[0].provisional


def test_the_crew_settles_the_changes_it_tried_with_its_reasons(store, tmp_path):
    parts = Parts.made(tmp_path)
    kept = SettledChange("c1", "kept", "chasers better in generations 2 and 3; runners level")
    third = carryOn(Unit("l1", UnitKind.generation, 3))
    parts.crew.decisions = [carryOn(change=Change("c1", "h", "e", 1)), replace(third, settled=(kept,))]
    loop(store, parts).run(steps=10)
    [line] = store.ledger()
    assert (line.status, line.judgement) == ("kept", "chasers better in generations 2 and 3; runners level")


def test_a_discarded_change_is_reverted_before_the_next_unit_which_runs_where_the_last_one_ran(store, tmp_path):
    parts = Parts.made(tmp_path)
    dropped = SettledChange("c1", "discarded", "level for a generation, as the trend before it")
    third = carryOn(Unit("l1", UnitKind.generation, 3))
    parts.crew.decisions = [carryOn(change=Change("c1", "h", "e", 1)), replace(third, settled=(dropped,))]
    loop(store, parts).run(steps=12)
    assert parts.applier.reverted[-1] == ("c1",)
    assert parts.trainer.started[-1] == (third.next, "c1")  # no new change: where the last unit ran, c1 reverted


def test_settling_a_change_never_tried_breaks_the_contract(store, tmp_path):
    parts = Parts.made(tmp_path)
    parts.crew.decisions = [replace(carryOn(), settled=(SettledChange("nope", "kept", "why"),))]
    loop(store, parts).run(steps=3)
    assert store.ledger() == []  # asked once more, then the safe default


def test_a_restarted_orchestrator_goes_on_where_the_last_one_stopped(store, tmp_path):
    parts = Parts.made(tmp_path)
    parts.crew.decisions = [carryOn()]
    loop(store, parts).run(steps=3)
    assert loop(store, parts).step() == Step.decide  # a new orchestrator, the same channel


def test_the_crews_custom_probes_are_recorded_and_noted(store, tmp_path):
    parts = Parts.made(tmp_path)
    probe = CustomProbe("night-ends", "probes/night_ends.py", "abc123", "how do nights end?", "Jack home in 9 of 10")
    parts.crew.decisions = [Decision(Trend.learning, SECOND, None, (), (probe,))]
    loop(store, parts).run(steps=4)
    [made] = store.probes()
    assert (made.name, made.madeAfter, made.finding) == ("night-ends", FIRST.label, "Jack home in 9 of 10")
