"""The research loop's components as they are filled for now: the gate, the
trainer, the applier, the crew, the reporter and the setup, on a scratch repository."""

import json
import sys
import time
from datetime import timedelta
from pathlib import Path

import pytest

from packages.research.tests.repositories import LEAGUE_CONFIG, commitFiles, git, studyRepository
from whitechapel.research import __main__ as cli
from whitechapel.research import __main__ as research
from whitechapel.research.agent.agent_error import AgentError
from whitechapel.research.agent.agent_job import AgentJob
from whitechapel.research.agent.claude_code_agent import lastJson, prompt
from whitechapel.research.applier.league_applier import LeagueApplier
from whitechapel.research.contracts import codec
from whitechapel.research.contracts.briefing import Briefing
from whitechapel.research.contracts.change import Change
from whitechapel.research.contracts.custom_probe import CustomProbe
from whitechapel.research.contracts.decision import Decision
from whitechapel.research.contracts.message_kind import MessageKind
from whitechapel.research.contracts.settled_change import SettledChange
from whitechapel.research.contracts.trainer_state import TrainerState
from whitechapel.research.contracts.trend import Trend
from whitechapel.research.contracts.unit import Unit
from whitechapel.research.contracts.unit_kind import UnitKind
from whitechapel.research.contracts.verdict import Verdict
from whitechapel.research.crew.agent_crew import AgentCrew
from whitechapel.research.gate.repository_gate import RepositoryGate
from whitechapel.research.reporter.note_reporter import NoteReporter
from whitechapel.research.research_config import ResearchConfig
from whitechapel.research.store.study_store import StudyStore
from whitechapel.research.trainer.local_trainer import LocalTrainer

FAKE_LEAGUE = (sys.executable, str(Path(__file__).parent / "scripts" / "fake_league.py"))
GENERATION = Unit("l1", UnitKind.generation, 1)


@pytest.fixture
def study(tmp_path, monkeypatch) -> ResearchConfig:
    monkeypatch.chdir(tmp_path)  # the loop runs from the repository's root
    return studyRepository(tmp_path)


def crewCommit(study: ResearchConfig, files: dict[str, str]) -> str:
    return commitFiles(study.crewCheckout, files, "the crew's change")


def test_the_gate_accepts_a_change_that_keeps_the_harness_and_passes_the_checks(study):
    commit = crewCommit(study, {"league.toml": LEAGUE_CONFIG.replace("100", "200")})
    assert RepositoryGate(study).check(commit).accepted


def test_the_gate_rejects_a_change_to_the_harness(study):
    result = RepositoryGate(study).check(crewCommit(study, {"Makefile": "all:\n\techo\n"}))
    assert not result.accepted and "harness: Makefile" in result.reason


def test_the_gate_rejects_a_change_to_the_fixed_opponents(study):
    result = RepositoryGate(study).check(crewCommit(study, {"league.toml": LEAGUE_CONFIG.replace("greedy", "random")}))
    assert not result.accepted and "player.runner.pool" in result.reason


def test_the_gate_rejects_a_reward_change_without_a_test_and_takes_one_with(study):
    shaper = "packages/env/src/whitechapel/env/rl/shaping/new_shaper.py"
    alone = RepositoryGate(study).check(crewCommit(study, {shaper: "x = 1\n"}))
    assert not alone.accepted and "without a test" in alone.reason
    tested = crewCommit(study, {shaper: "x = 2\n", "packages/env/tests/rl/test_new_shaper.py": "def test(): ...\n"})
    assert RepositoryGate(study).check(tested).accepted


def test_the_gate_rejects_a_change_whose_checks_fail_and_one_that_isnt_a_commit(study):
    failing = ResearchConfig(**{**study.__dict__, "gateCommands": ("false",)})
    result = RepositoryGate(failing).check(crewCommit(study, {"notes.md": "x\n"}))
    assert not result.accepted and result.reason.startswith("false failed")
    assert "no commit" in RepositoryGate(study).check("0" * 40).reason


def waitFor(trainer: LocalTrainer, unit: Unit) -> TrainerState:
    for _ in range(200):
        state = trainer.status(unit).state
        if state != TrainerState.running:
            return state
        time.sleep(0.05)
    raise AssertionError("the unit never finished")


def test_the_trainer_runs_a_generation_as_the_leagues_command_and_records_its_commit(study):
    trainer = LocalTrainer(study, FAKE_LEAGUE)
    head = git(study.trainerCheckout, "rev-parse", "HEAD")
    trainer.start(GENERATION, head)
    assert waitFor(trainer, GENERATION) == TrainerState.done and trainer.recordedCommit(GENERATION) == head
    calls = (study.trainerCheckout / "league-calls.txt").read_text()
    assert "--name l1" in calls and "--generations 1" in calls and "--warm-up" not in calls


def test_a_warm_up_rounds_then_finishes_before_the_first_generation(study):
    warm = ResearchConfig(**{**study.__dict__, "curriculum": "w"})
    trainer = LocalTrainer(warm, FAKE_LEAGUE)
    for unit in (Unit("l1", UnitKind.warmupRound, 1), GENERATION):
        trainer.start(unit, "c")
        waitFor(trainer, unit)
    calls = (study.trainerCheckout / "league-calls.txt").read_text().splitlines()
    assert ["--warm-up-round" in calls[0], "--warm-up-finish" in calls[1], "--generations 1" in calls[2]] == [True] * 3


def test_a_unit_that_fails_says_why(study):
    trainer = LocalTrainer(study, (*FAKE_LEAGUE, "--fail"))
    trainer.start(GENERATION, "c")
    assert waitFor(trainer, GENERATION) == TrainerState.failed
    assert trainer.status(GENERATION).reason.startswith("exit 1")


def test_the_applier_reverts_the_discarded_changes_and_runs_the_unit_with_them_out(study):
    applier = LeagueApplier(study, LocalTrainer(study, FAKE_LEAGUE), sync=("true",))
    dropped = crewCommit(study, {"league.toml": LEAGUE_CONFIG.replace("100", "300")})
    kept = crewCommit(study, {"notes.txt": "kept\n"})
    applied = applier.apply(GENERATION, kept, (dropped,))
    assert (
        applied.commit
        == git(study.trainerCheckout, "rev-parse", "HEAD")
        == git(study.crewCheckout, "rev-parse", "HEAD")
    )
    assert (study.trainerCheckout / "league.toml").read_text() == LEAGUE_CONFIG  # the discarded change is out
    assert (study.trainerCheckout / "notes.txt").read_text() == "kept\n"


def test_the_applier_runs_the_unit_at_the_decisions_commit(study):
    commit = crewCommit(study, {"league.toml": LEAGUE_CONFIG.replace("100", "300")})
    applied = LeagueApplier(study, LocalTrainer(study, FAKE_LEAGUE), sync=("true",)).apply(GENERATION, commit)
    assert applied.commit == commit and git(study.trainerCheckout, "rev-parse", "HEAD") == commit


class AnsweringAgent:
    """Stands in for a model: answers every job with `answer`, keeping the jobs."""

    def __init__(self, answer: str):
        self.answer, self.jobs = answer, []

    def run(self, job: AgentJob) -> str:
        self.jobs.append(job)
        return self.answer


def briefing() -> Briefing:
    return Briefing(GENERATION, (Verdict.judged("p", 0.5, None, 0.1),), (), (), None)


def test_the_crew_works_in_its_checkout_and_its_change_must_be_a_commit_there(study):
    commit = crewCommit(study, {"league.toml": LEAGUE_CONFIG.replace("100", "150")})
    decision = Decision(Trend.stalled, Unit("l1", UnitKind.generation, 2), Change(commit, "h", "e", 1), ())
    agent = AnsweringAgent(json.dumps(codec.decisionPayload(decision)))
    assert AgentCrew(study, agent).decide(briefing()) == decision
    assert agent.jobs[0].workdir == study.crewCheckout and "your briefing (JSON)" in agent.jobs[0].inputs
    invented = Decision(Trend.stalled, None, Change("f" * 40, "h", "e", 1), ())
    with pytest.raises(ValueError, match="isn't on the branch"):
        AgentCrew(study, AnsweringAgent(json.dumps(codec.decisionPayload(invented)))).decide(briefing())


def test_the_note_says_what_a_person_reads_after_a_unit(tmp_path):
    study = ResearchConfig(study="s")
    with StudyStore(tmp_path / "s.sqlite") as store:
        store.post(MessageKind.verdict, "evaluator", GENERATION, codec.verdictsPayload(briefing().verdicts))
        probe = CustomProbe("night-ends", "probes/night_ends.py", "abc12345", "how do nights end?", "home 9 in 10")
        dropped = SettledChange("c1", "discarded", "level for two generations, as before it")
        decision = Decision(Trend.learning, Unit("l1", UnitKind.generation, 2), None, (), (probe,), (dropped,))
        store.post(MessageKind.decision, "crew", GENERATION, codec.decisionPayload(decision))
        store.recordProbes(GENERATION, decision.probes)
        note = NoteReporter(ResearchConfig(**study.__dict__), store)
        text = note.note(GENERATION).read_text()
    assert "l1 generation 1 done" in text and "p: 50%" in text and "next:     l1 generation 2" in text
    assert "Waiting for you (0)" in text and "Ideas tried: 0" in text
    assert "Custom probes made (1)" in text and "night-ends (probes/night_ends.py at abc12345)" in text
    assert "discarded: c1, because level for two generations, as before it" in text


def test_setup_makes_the_branch_and_both_working_copies_seeing_the_training_folder(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    git(tmp_path, "init", "-q", "-b", "main")
    commitFiles(tmp_path, {"README": "x\n", ".gitignore": "training/\n"}, "start")
    (tmp_path / "training").mkdir()
    cli.setUp(ResearchConfig(study="s"))
    config = ResearchConfig(study="s")
    assert git(tmp_path, "rev-parse", "--verify", config.branch)
    for checkout in (config.crewCheckout, config.trainerCheckout):
        assert (checkout / "README").exists() and (checkout / "training").resolve() == (tmp_path / "training").resolve()


def test_an_agents_answer_is_the_last_json_object_of_its_message():
    assert json.loads(lastJson('thinking...\n```json\n{"a": 1}\n```\ndone')) == {"a": 1}
    assert json.loads(lastJson('first {"a": 1} then {"b": {"c": 2}}')) == {"b": {"c": 2}}
    with pytest.raises(AgentError, match="no JSON"):
        lastJson("I couldn't decide")


def test_an_agents_prompt_holds_its_instructions_inputs_and_commands(tmp_path):
    instructions = tmp_path / "i.md"
    instructions.write_text("# Do the thing")
    job = AgentJob(instructions, {"briefing": "{}"}, ("make lint",), tmp_path, timedelta(minutes=1))
    text = prompt(job)
    assert text.startswith("# Do the thing") and "## briefing\n{}" in text and "- make lint" in text


def test_the_status_shows_each_change_and_why_the_crew_kept_or_discarded_it(tmp_path):
    with StudyStore(tmp_path / "s.sqlite") as store:
        store.post(MessageKind.applied, "applier", GENERATION, {"commit": "a"})
        store.addChange(
            GENERATION, Change("c1abcdef9", "the critic learns more", "police better", 2), provisional=False
        )
        store.setStatus("c1abcdef9", "kept", "police better beyond noise and beyond their trend")
        assert "c1abcdef kept: the critic learns more (because police better beyond noise and beyond their trend)" in (
            research.status(store)
        )
