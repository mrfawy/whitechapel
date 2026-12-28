"""A study's report (research/study_report.py): every done job's agents in
the order their jobs ended, numbered so, each with its rating and its score against the
latest version's mix as the benchmark keeps them (or not measured), each
population's best, the jobs that fail, run or wait, the promotions, and a
plot per population by job number, its ratings and the latest mix; it measures nothing."""

import pytest

from packages.research.tests.study_parts import doneJob, runTable, toyStudy, writeConstraints
from thoth.agents.checkpoint import Checkpoint
from thoth.agents.networks import NetworkSpec
from thoth.agents.paths import portable
from thoth.core.testing.present import present
from thoth.research.study_report import StudyReport
from thoth.train.benchmark.benchmark import Benchmark
from thoth.train.benchmark.benchmark_ruler import BenchmarkRuler
from thoth.train.benchmark.benchmark_store import BenchmarkStore
from thoth.train.benchmark.contestant import Contestant
from thoth.train.benchmark.entrant import Entrant
from thoth.train.estimate import Estimate
from thoth.train.testing.fixed_scores import fixedScore
from thoth.train.win_record import WinRecord
from toychase.toy import GAME
from toychase.toy_side import ToySide

BENCHMARK = 'games = 4\n[anchors]\nrunner = ["greedy", "random"]\nchaser = ["random", "greedy"]\n'
# the anchors' table: each side's greedy dominates its random, so each side's mix is its greedy
ANCHORS_TABLE = {("greedy", "random"): 4, ("greedy", "greedy"): 2, ("random", "random"): 2, ("random", "greedy"): 0}


def writeBenchmark() -> None:
    path = Benchmark.path("toy")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(BENCHMARK)


def opened() -> BenchmarkStore:
    return BenchmarkStore(Benchmark.load(GAME))


@pytest.fixture
def study(tmp_path):
    """The toy chase's study, its benchmark's version 0 solved."""
    writeBenchmark()
    with opened() as store:
        for (runner, chaser), wins in ANCHORS_TABLE.items():
            store.addMatches(Contestant("runner", runner), [(Contestant("chaser", chaser), WinRecord(wins, 4))])
        BenchmarkRuler(GAME, store, 1).completeVersion()
    with toyStudy(tmp_path) as studied:
        yield studied


def lastOf(study, label: str) -> str:
    return portable(study.setup.runsFolder / label / "last.pt")


def measuredAt(study, label: str, rate: float) -> None:
    """The job's agent, saved as its run would, measured against the latest version's mix at `rate`."""
    path = study.setup.runsFolder / label / "last.pt"
    Checkpoint.new(GAME, ToySide.runner, NetworkSpec.of("mlp", hidden=8), {}).save(path)
    with opened() as store:
        fixedScore(BenchmarkRuler(GAME, store, 1), lastOf(study, label), ToySide.runner, rate)


def test_each_done_jobs_agent_shows_its_rating_and_its_score_or_that_it_was_not_measured(study):
    doneJob(study, runTable("measured"), description="the first idea")
    doneJob(study, runTable("unmeasured"))
    measuredAt(study, "measured", 0.75)
    lines = StudyReport.of(study).text().splitlines()
    measured = next(line for line in lines if " measured " in line)
    unmeasured = next(line for line in lines if " unmeasured " in line)
    assert lines.index(measured) < lines.index(unmeasured)  # in the order the jobs ended
    assert "75.0% ±" in measured and measured.endswith("the first idea") and "not measured" not in measured
    assert unmeasured.count("not measured") == 2
    best = f"runner's best against the mix now: {lastOf(study, 'measured')} (measured), 75.0% ±"
    assert any(line.startswith(best) for line in lines)
    assert any(line.startswith(f"runner's highest rating: {lastOf(study, 'measured')} (measured), ") for line in lines)


def test_after_a_promotion_an_agent_keeps_its_rating_and_shows_the_version_it_joined(study):
    doneJob(study, runTable("before"))
    measuredAt(study, "before", 0.9)
    agent = lastOf(study, "before")
    with opened() as store:
        store.promote("a-job", {"runner": (Entrant(agent, Estimate(0.9, 0.001)),)})
        for chaser in ("random", "greedy"):  # its matches against every rival member, as the promotion played them
            store.addMatches(Contestant("runner", agent), [(Contestant("chaser", chaser), WinRecord(4, 4))])
        BenchmarkRuler(GAME, store, 1).completeVersion()
    text = StudyReport.of(study).text()
    row = next(line for line in text.splitlines() if " before " in line)
    assert "(member from version 1)" in row and " ±" in row
    assert "the benchmark's mix now (version 1):" in text
    assert f": added runner: {agent}" in text and "  version 1, " in text and ", from a-job" in text


def test_before_its_members_matches_the_mix_is_not_solved_yet(tmp_path):
    writeBenchmark()
    with toyStudy(tmp_path) as studied:
        assert "the benchmark's version 0: its mix not solved yet" in StudyReport.of(studied).text()


def test_the_jobs_that_wait_are_listed_with_what_they_try(study):
    study.add(runTable("next-idea"), description="a wider network")
    assert "waiting: next-idea: a wider network" in StudyReport.of(study).text()


def test_the_table_numbers_the_jobs_in_the_order_they_ended(study):
    doneJob(study, runTable("first"))
    doneJob(study, runTable("second"))
    lines = StudyReport.of(study).text().splitlines()
    numbered = [line.split()[:2] for line in lines if " first " in line or " second " in line]
    assert [number for number, _ in numbered] == ["1", "2"]


def test_the_plot_has_the_anchors_at_0_each_job_at_its_number_and_the_mix_by_job(study):
    doneJob(study, runTable("first"))
    doneJob(study, runTable("second"))
    measuredAt(study, "first", 0.75)
    measuredAt(study, "second", 0.25)
    chart = StudyReport.of(study).chart(ToySide.runner)
    assert chart.jobs == 2 and chart.promotions == ()
    assert sorted((point.at, point.name) for point in chart.members) == [(0, "greedy"), (0, "random")]
    assert [(point.at, point.name) for point in chart.tried] == [(1, "first"), (2, "second")]
    assert present(chart.highest).name == "first"
    assert chart.mixVersion == 0 and chart.mix == ((0, 1.0),)  # the anchors' greedy, all of it


def test_a_promotion_shows_after_the_last_job_before_it_and_its_agent_at_its_jobs_number(study):
    doneJob(study, runTable("before"))
    measuredAt(study, "before", 0.9)
    agent = lastOf(study, "before")
    with opened() as store:
        store.promote("a-job", {"runner": (Entrant(agent, Estimate(0.9, 0.001)),)})
        for chaser in ("random", "greedy"):
            store.addMatches(Contestant("runner", agent), [(Contestant("chaser", chaser), WinRecord(4, 4))])
        BenchmarkRuler(GAME, store, 1).completeVersion()
    doneJob(study, runTable("after"))
    chart = StudyReport.of(study).chart(ToySide.runner)
    assert chart.promotions == ((1, 1.5),)
    assert (1, agent) in [(point.at, point.name) for point in chart.members] and chart.tried == ()
    assert chart.mixVersion == 1 and sum(share for _, share in chart.mix) == pytest.approx(1.0)


def test_the_report_is_written_as_a_summary_and_a_plot_per_population(study):
    doneJob(study, runTable("measured"))
    measuredAt(study, "measured", 0.75)
    written = StudyReport.of(study).write()
    assert [path.name for path in written] == ["summary.txt", "runner_progress.png", "chaser_progress.png"]
    assert all(path.stat().st_size > 0 for path in written)


def test_the_report_shows_each_growing_budget_now_and_what_the_next_promotion_earns(tmp_path):
    writeBenchmark()
    with toyStudy(tmp_path, lambda: 1) as studied:
        writeConstraints(GAME, "[runner.ppo]\nbudget = { start = 256, growth = 2.0, cap = 1_024 }\n")
        text = StudyReport.of(studied).text()
    assert "budgets at version 1 (the next promotion earns the next):" in text
    assert "  run runner.ppo.budget: 512 (1,024 at version 2; cap 1,024)" in text
