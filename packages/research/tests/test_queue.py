"""A study's queue (research/study.py, job_queue.py, queue_command.py): jobs
added checked, taken by priority, chained by the agents they name, claimed by
one runner only, released and stopped."""

import argparse

import pytest

from packages.research.tests.study_parts import doneJob, runTable, toyStudy
from thoth.agents.paths import portable
from thoth.core.testing.present import present
from thoth.research import paths, queue_command
from thoth.research.job_listing import jobShown, jobsListing
from thoth.research.models import JobKind, JobState
from thoth.research.study import Study
from thoth.train import paths as trainPaths
from thoth.train.stop_flag import StopFlag


@pytest.fixture
def study(tmp_path):
    with toyStudy(tmp_path) as opened:
        yield opened


def test_a_run_config_is_a_job_named_by_its_run_label_that_declares_its_budget(study):
    job = study.add(runTable("a"), parent=None, change="the first")
    assert (job.label, job.kind, job.state, job.priority, job.cost) == ("a", JobKind.run, JobState.waiting, 0, 512)
    assert job.table == runTable("a") and job.change == "the first" and job.commit  # the commit it was added on
    assert [listed.label for listed in study.queue.jobs()] == ["a"]


def test_a_run_whose_length_is_not_the_harnesss_is_refused(study):
    table = runTable("long")
    table["runner"]["ppo"]["budget"] = 1024
    with pytest.raises(
        ValueError, match=r"the harness fixes every run's length: \[runner.ppo\] budget is 1,024, not 512"
    ):
        study.add(table)
    with pytest.raises(ValueError, match="eval-games is 8, not 4"):
        study.add(runTable("more", extra={"eval-games": 8}))
    assert study.queue.jobs() == []


def test_a_job_needs_a_label_of_its_own_and_the_studys_game(study):
    study.add(runTable("a"))
    with pytest.raises(ValueError, match="a is a job of the queue already"):
        study.add(runTable("a"))
    with pytest.raises(ValueError, match="a run job is named by its run-label"):
        study.add(runTable(""))
    with pytest.raises(ValueError, match="names its game, not 'tictactoe'"):
        study.add(runTable("b", game="tictactoe", side="cross"))


def test_a_job_names_the_recipe_it_starts_from_by_a_jobs_label(study):
    study.add(runTable("a"))
    assert study.add(runTable("b"), parent="a", change="greedy opponents").parent == "a"
    with pytest.raises(ValueError, match="no job 'x' in the queue"):
        study.add(runTable("c"), parent="x")


def test_a_job_that_starts_from_another_jobs_agent_waits_until_that_job_is_done(study):
    study.add(runTable("warm-up"))
    start = portable(study.setup.runsFolder / "warm-up" / "last.pt")
    then = runTable("then")
    then["runner"]["start"] = start
    del then["runner"]["actor"]  # a checkpoint brings its own network
    assert study.add(then).waitingFor == ["warm-up"]
    assert [job.label for job in study.queue.startable()] == ["warm-up"]
    assert present(study.queue.claim("runner one")).label == "warm-up"
    assert study.queue.claim("runner one") is None  # "then" still waits
    study.queue.finish("warm-up", 512)
    assert present(study.queue.claim("runner one")).label == "then"


def test_a_job_naming_an_agent_no_job_makes_is_refused(study):
    table = runTable("then")
    table["training-opponents"] = [portable(study.setup.runsFolder / "nobody" / "last.pt")]
    with pytest.raises(ValueError, match="no job 'nobody' in the queue"):
        study.add(table)


def test_a_runner_takes_the_highest_priority_first_then_the_oldest(study):
    for label, priority in (("old", 0), ("urgent", 2), ("new", 0), ("later", -1)):
        study.add(runTable(label), priority=priority)
    assert [job.label for job in study.queue.startable()] == ["urgent", "old", "new", "later"]
    study.queue.reprioritised("later", 3)
    study.queue.reprioritised("urgent", -3)
    assert [job.label for job in study.queue.startable()] == ["later", "old", "new", "urgent"]


def test_two_runners_never_take_one_job(tmp_path, study):
    study.add(runTable("a"))
    with toyStudy(tmp_path) as other:  # another process's view of the same file
        assert study.queue.claimed("a", "runner one") and not other.queue.claimed("a", "runner two")
        assert other.queue.claim("runner two") is None
    job = study.queue.job("a")
    assert (job.state, job.runner) == (JobState.running, "runner one")


def test_a_running_job_whose_runner_died_is_released_to_be_started_again(study):
    study.add(runTable("a"))
    study.queue.claim("runner one")
    study.queue.release("a")
    assert study.queue.job("a").state == JobState.waiting
    assert present(study.queue.claim("runner two")).runner == "runner two"
    study.queue.finish("a", 512)
    with pytest.raises(ValueError, match="only a running job is released: a is done"):
        study.queue.release("a")


def test_only_a_waiting_job_is_removed_and_none_another_waits_for(study):
    study.add(runTable("a"))
    then = runTable("then", extra={"training-opponents": [portable(study.setup.runsFolder / "a" / "last.pt")]})
    study.add(then)
    with pytest.raises(ValueError, match="then wait for a: remove them first"):
        queue_command.removed(study, argparse.Namespace(job="a"))
    queue_command.removed(study, argparse.Namespace(job="then"))
    study.queue.claim("runner")
    with pytest.raises(ValueError, match="only a waiting job is removed: a is running"):
        study.queue.remove("a")
    assert [job.label for job in study.queue.jobs()] == ["a"]


def test_a_running_job_is_stopped_by_its_flag_and_a_waiting_one_is_not(study):
    study.add(runTable("a"))
    with pytest.raises(ValueError, match="only a running job is stopped: a is waiting"):
        queue_command.stopped(study, argparse.Namespace(job="a"))
    study.queue.claim("runner")
    queue_command.stopped(study, argparse.Namespace(job="a"))
    assert StopFlag(study.setup.runsFolder / "a").raised
    assert "running, stopping" in jobsListing(study, study.setup.ruler(1))


def test_the_list_says_each_jobs_state_and_decisions_and_show_says_one_in_full(study):
    doneJob(study, runTable("a"), decisions=500)
    study.add(runTable("c"))
    listing = jobsListing(study, study.setup.ruler(1)).splitlines()
    assert listing[0] == "toy's study, benchmark v1: 500 of 10,000 decisions spent"
    assert listing[2].split()[:5] == ["a", "run", "done", "0", "500"] and listing[3].split()[4] == "(512)"
    shown = jobShown(study, study.setup.ruler(1), study.queue.job("c"))
    assert shown.startswith("c: a run job, waiting, priority 0") and '"run-label": "c"' in shown
    assert "evaluations (decisions: win rate): none yet" in shown


def test_a_league_config_is_a_job_named_by_its_league_that_declares_its_generations_budgets(study):
    table = {
        "game": "toy",
        "name": "l1",
        "generations": 2,
        "main-exploiters": False,
        "runner": {"base": "new", "main-budget": 100, "exploiter-budget": 10},
        "chaser": {"base": "new", "main-budget": 50, "exploiter-budget": 10},
    }
    job = study.add(table)
    assert (job.kind, job.label, job.cost) == (JobKind.league, "l1", 2 * (100 + 10 + 50 + 10))
    with pytest.raises(ValueError, match="runs a set number of generations"):
        study.add(table | {"name": "forever", "generations": 0})


def test_a_study_opens_from_its_harness_file(tmp_path):
    (paths.HARNESSES).mkdir(parents=True)
    (paths.HARNESSES / "toy.toml").write_text('game = "toy"\n[run]\nbudget = 512\n')
    (trainPaths.BENCHMARKS / "toy").mkdir(parents=True)
    (trainPaths.BENCHMARKS / "toy" / "v1.toml").write_text('[runner]\npool = ["greedy"]\n[chaser]\npool = ["random"]\n')
    with Study.open("toy") as opened:
        assert opened.setup.harness.run.budget == 512 and opened.setup.folder == paths.STUDIES / "toy"
    (paths.HARNESSES / "tictactoe.toml").write_text('game = "toy"\n')
    with pytest.raises(ValueError, match="is toy's harness, not tictactoe's"):
        Study.open("tictactoe")
