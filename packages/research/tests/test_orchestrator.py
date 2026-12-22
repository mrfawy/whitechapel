"""The orchestrator (research/orchestrator.py): each turn's fixed steps, its safe defaults, and the human."""

from pathlib import Path

import pytest

from packages.research.tests.fakes import HEAD, Parts
from whitechapel.research.agent.agent_error import AgentError
from whitechapel.research.contracts.change import Change
from whitechapel.research.contracts.custom_probe import CustomProbe
from whitechapel.research.contracts.decision import Decision
from whitechapel.research.contracts.message_kind import MessageKind
from whitechapel.research.contracts.question import Question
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
        MessageKind.applied, MessageKind.unitDone, MessageKind.verdict, MessageKind.diagnosis,
        MessageKind.decision, MessageKind.note,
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


def test_a_change_with_no_pick_to_beat_is_judged_by_the_verdicts_of_its_units(store, tmp_path):
    parts = Parts.made(tmp_path)
    parts.crew.decisions = [carryOn(change=Change("c1", "h", "e", 1)), carryOn(Unit("l1", UnitKind.generation, 3))]
    parts.evaluator.verdicts = (Verdict.judged("player", 0.7, 0.5, 0.05),)
    loop(store, parts).run(steps=10)  # c1's one unit trained and assessed
    assert store.ledger()[0].status == "kept"


def judgedChange(store, tmp_path, *verdicts: Verdict) -> str:
    """A change decided with a pick per population, judged after its one unit by `verdicts`: its status."""
    parts = Parts.made(tmp_path)
    parts.evaluator.picks = {"player.runner": "runner-g1.pt", "player.chaser": "chaser-g1.pt"}
    parts.evaluator.changeVerdicts = verdicts
    parts.crew.decisions = [carryOn(change=Change("c1", "h", "e", 1)), carryOn(Unit("l1", UnitKind.generation, 3))]
    loop(store, parts).run(steps=10)
    assert parts.evaluator.judgedChanges == [parts.evaluator.picks]  # the picks from when it was decided
    return store.ledger()[0].status


def test_a_change_is_judged_over_its_trial_against_the_picks_from_when_it_was_decided(store, tmp_path):
    better, level = Verdict.judged("player.runner", 0.56, 0.5, 0.05), Verdict.judged("player.chaser", 0.5, 0.5, 0.05)
    assert judgedChange(store, tmp_path, better, level) == "kept"
    [line] = store.ledger()
    assert (
        line.judgement
        == "player.runner better: 56.0% against 50.0% (± 5.0%); player.chaser level: 50.0% against 50.0% (± 5.0%)"
    )


def test_a_change_that_makes_a_population_worse_is_discarded_even_if_another_got_better(store, tmp_path):
    better, worse = Verdict.judged("player.runner", 0.6, 0.5, 0.05), Verdict.judged("player.chaser", 0.4, 0.5, 0.05)
    assert judgedChange(store, tmp_path, better, worse) == "discarded"


def test_a_change_no_population_got_better_with_is_discarded(store, tmp_path):
    level = Verdict.judged("player.runner", 0.52, 0.5, 0.05)
    assert judgedChange(store, tmp_path, level) == "discarded"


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
