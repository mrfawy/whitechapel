"""A study's report (research/study_report.py), from its data alone, none
of the research agent's words: every done job's agents in
the order their jobs ended, numbered so, each with its rating and its score against the
latest version's mix as the benchmark keeps them (or not measured), each
population's best, the benchmark's best member, the jobs that fail, run or wait, the promotions, and a
plot per population by job number, its ratings, the best member starred, and the latest mix; it measures nothing."""

import pytest

from packages.research.tests.report_parts import (
    lastOf,
    measuredAt,
    opened,
    promoted,
    promotedFrom,
    savedAgent,
    savedAt,
    solvedStudy,
    writeBenchmark,
)
from packages.research.tests.study_parts import doneJob, runTable, toyStudy, writeConstraints
from thoth.core.testing.present import present
from thoth.research.study_report import StudyReport
from thoth.train.benchmark.benchmark_ruler import BenchmarkRuler
from thoth.train.benchmark.contestant import Contestant
from thoth.train.benchmark.entrant import Entrant
from thoth.train.estimate import Estimate
from thoth.train.win_record import WinRecord
from toychase.toy import GAME
from toychase.toy_side import ToySide


@pytest.fixture
def study(tmp_path):
    """The toy chase's study, its benchmark's version 0 solved."""
    with solvedStudy(tmp_path) as studied:
        yield studied


def test_each_done_jobs_agent_shows_its_rating_and_its_score_or_that_it_was_not_measured(study):
    doneJob(study, runTable("measured"), description="the first idea")
    doneJob(study, runTable("unmeasured"))
    measuredAt(study, "measured", 0.75)
    lines = StudyReport.of(study).text().splitlines()
    measured = next(line for line in lines if " measured " in line)
    unmeasured = next(line for line in lines if " unmeasured " in line)
    assert lines.index(measured) < lines.index(unmeasured)  # in the order the jobs ended
    assert "75.0% ±" in measured and "not measured" not in measured
    assert unmeasured.count("not measured") == 2
    best = f"runner's best against the mix now: {lastOf(study, 'measured')} (measured), 75.0% ±"
    assert any(line.startswith(best) for line in lines)
    # no job's agent is a member: the best is an anchor, the greedy runner, even with the greedy chaser
    assert "runner's best agent: greedy, not made by the study's jobs; worst match 50% vs greedy" in lines


def test_the_report_holds_no_words_of_the_research_agents_only_what_the_data_says(study):
    doneJob(study, runTable("done"), description="the first idea")
    measuredAt(study, "done", 0.75)
    study.add(runTable("next"), description="a wider network")
    agent = lastOf(study, "done")
    with opened() as store:
        store.promote("the first idea worked", {"runner": (Entrant(agent, Estimate(0.75, 0.001)),)})
    text = StudyReport.of(study).text()
    assert "the first idea" not in text and "a wider network" not in text and "waiting: next" in text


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
    assert f": added runner: {agent}" in text and "  version 1, " in text


def test_before_its_members_matches_the_mix_is_not_solved_yet(tmp_path):
    writeBenchmark()
    with toyStudy(tmp_path) as studied:
        assert "the benchmark's version 0: its mix not solved yet" in StudyReport.of(studied).text()


def test_the_jobs_that_wait_are_listed(study):
    study.add(runTable("next-idea"))
    assert "waiting: next-idea" in StudyReport.of(study).text()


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
    assert (present(chart.best).at, present(chart.best).name) == (0, "greedy")  # the best member: an anchor
    assert chart.mixVersion == 0 and chart.mix == ((0, 1.0),)  # the anchors' greedy, all of it


def test_the_star_is_the_member_hardest_to_beat_not_the_highest_rating(study):
    doneJob(study, runTable("solid"))
    savedAgent(study, "solid")
    promoted(study, "solid", 0.75)  # a member: 75% against each chaser
    doneJob(study, runTable("flashy"))
    measuredAt(study, "flashy", 0.95)  # 95% against the mix alone: no member, its worst match unknown
    report = StudyReport.of(study)
    chart = report.chart(ToySide.runner)
    flashy = next(point for point in chart.tried if point.name == "flashy")
    assert flashy.rating.value > present(chart.best).rating.value
    assert (present(chart.best).at, present(chart.best).name) == (1, "solid")
    assert "runner's best agent: #1 solid, rating " in report.text() and ", worst match 75% vs random" in report.text()


def test_a_promotion_shows_after_the_last_job_before_it_and_its_agent_at_its_jobs_number(study):
    doneJob(study, runTable("before"))
    measuredAt(study, "before", 0.9)
    agent = promoted(study, "before", 1.0)
    doneJob(study, runTable("after"))
    chart = StudyReport.of(study).chart(ToySide.runner)
    assert chart.promotions == ((1, 1.5),)
    assert (1, agent) in [(point.at, point.name) for point in chart.members] and chart.tried == ()
    assert chart.mixVersion == 1 and sum(share for _, share in chart.mix) == pytest.approx(1.0, abs=1e-3)


def test_a_member_promoted_from_a_job_is_that_jobs_though_not_its_own_agent(study):
    doneJob(study, runTable("before"))
    doneJob(study, runTable("maker"))
    measuredAt(study, "maker", 0.5)  # its own agent: its pick, as a league's
    inner = promotedFrom("maker", savedAt(study.setup.leaguesFolder / "maker" / "runs" / "g1" / "last.pt"), 0.75)
    report = StudyReport.of(study)
    chart = report.chart(ToySide.runner)
    assert (2, inner) in [(point.at, point.name) for point in chart.members]
    assert (present(chart.best).at, present(chart.best).name) == (2, "maker")
    assert 2 in [at for at, _ in chart.mix]
    assert "runner's best agent: #2 maker, rating " in report.text()


def test_a_member_promoted_from_what_is_not_one_of_the_study_jobs_is_not_the_studys(study):
    outsider = promotedFrom("elsewhere", savedAt(study.setup.folder / "outside" / "last.pt"), 0.75)
    report = StudyReport.of(study)
    assert (0, outsider) in [(point.at, point.name) for point in report.chart(ToySide.runner).members]
    assert f"runner's best agent: {outsider}, not made by the study's jobs; " in report.text()


def test_the_report_is_written_as_a_summary_a_plot_per_population_and_the_jobs_configs(study):
    doneJob(study, runTable("measured"))
    measuredAt(study, "measured", 0.75)
    written = StudyReport.of(study).write()
    names = ["summary.txt", "runner_progress.png", "chaser_progress.png", "measured.toml"]
    assert [path.name for path in written] == names
    assert all(path.stat().st_size > 0 for path in written)


def test_the_report_shows_each_growing_budget_now_and_what_the_next_promotion_earns(tmp_path):
    writeBenchmark()
    with toyStudy(tmp_path, lambda: 1) as studied:
        writeConstraints(GAME, "[runner.ppo]\nbudget = { start = 256, growth = 2.0, cap = 1_024 }\n")
        text = StudyReport.of(studied).text()
    assert "budgets at version 1 (the next promotion earns the next):" in text
    assert "  run runner.ppo.budget: 512 (1,024 at version 2; cap 1,024)" in text
