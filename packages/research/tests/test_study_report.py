"""A study's report (research/study_report.py): every done job's agents in
the order their jobs ended, each with its score on the anchors and on the
pool now as the benchmark kept them (or not measured), each population's
best, the jobs that fail, run or wait, the promotions, and a plot per
population; it measures nothing."""

from datetime import datetime

import pytest

from packages.research.tests.study_parts import doneJob, runTable, toyStudy
from thoth.agents.paths import portable
from thoth.research.study_report import StudyReport
from thoth.train.benchmark.benchmark import Benchmark
from thoth.train.benchmark.benchmark_log import BenchmarkLog
from thoth.train.benchmark.benchmark_ruler import BenchmarkRuler
from thoth.train.benchmark.challenger import Challenger
from thoth.train.benchmark.promotion import Promotion
from thoth.train.testing.fixed_scores import fixedScore
from toychase.toy import GAME
from toychase.toy_side import ToySide

BENCHMARK = '[anchors]\nrunner = ["greedy", "random"]\nchaser = ["random", "greedy"]\n'


@pytest.fixture
def study(tmp_path):
    path = Benchmark.path("toy")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(BENCHMARK)
    with toyStudy(tmp_path) as opened:
        yield opened


def lastOf(study, label: str) -> str:
    return portable(study.setup.runsFolder / label / "last.pt")


def promoted(agent: str) -> None:
    """A promotion of `agent` into the chasers' pool, which a runner is measured against."""
    chosen = {"runner": (Challenger(agent, "chaser", 0.5, 0.01),)}
    BenchmarkLog("toy").append(Promotion(datetime(2026, 1, 1), "a-league", chosen, {"runner": ()}))


def test_each_done_jobs_agent_shows_its_benchmark_score_or_that_it_was_not_measured(study):
    doneJob(study, runTable("measured"), description="the first idea")
    doneJob(study, runTable("unmeasured"))
    fixedScore(BenchmarkRuler.forGame(GAME, 1), lastOf(study, "measured"), ToySide.runner, 0.75)
    lines = StudyReport.of(study).text().splitlines()
    measured = next(line for line in lines if " measured " in line)
    unmeasured = next(line for line in lines if " unmeasured " in line)
    assert lines.index(measured) < lines.index(unmeasured)  # in the order the jobs ended
    assert measured.count("75.0% ±") == 2 and measured.endswith("the first idea")  # on the anchors and the pool
    assert unmeasured.count("not measured") == 2
    best = f"runner's best on the pool now: {lastOf(study, 'measured')} (measured), 75.0% ±"
    assert any(line.startswith(best) for line in lines)


def test_after_a_promotion_an_agent_keeps_its_anchors_score_and_is_not_measured_on_the_new_pool(study):
    doneJob(study, runTable("before"))
    fixedScore(BenchmarkRuler.forGame(GAME, 1), lastOf(study, "before"), ToySide.runner, 0.75)
    promoted("league/deploy/chaser.pt")
    text = StudyReport.of(study).text()
    row = next(line for line in text.splitlines() if " before " in line)
    assert "75.0% ±" in row and row.count("not measured") == 1
    assert "the benchmark's pool now (log record 1):" in text
    assert "record 1, 2026-01-01 00:00, from a-league: challengers runner: league/deploy/chaser.pt" in text


def test_the_jobs_that_wait_are_listed_with_what_they_try(study):
    study.add(runTable("next-idea"), description="a wider network")
    assert "waiting: next-idea: a wider network" in StudyReport.of(study).text()


def test_the_report_is_written_as_a_summary_and_a_plot_per_population(study):
    doneJob(study, runTable("measured"))
    fixedScore(BenchmarkRuler.forGame(GAME, 1), lastOf(study, "measured"), ToySide.runner, 0.75)
    written = StudyReport.of(study).write()
    assert [path.name for path in written] == ["summary.txt", "runner_progress.png", "chaser_progress.png"]
    assert all(path.stat().st_size > 0 for path in written)
