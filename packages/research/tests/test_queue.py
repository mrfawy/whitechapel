"""A study's board (research/study.py, job_queue.py, queue_command.py): jobs
added checked at the end, taken in the board's order, one moved to the front,
chained by the agents they name, claimed by one runner only, cancelled
waiting or running, listed and shown."""

import argparse

import pytest

from packages.research.tests.study_parts import attempted, doneJob, runTable, toyStudy, writeConstraints
from thoth.agents.paths import portable
from thoth.core.testing.present import present
from thoth.research import paths, queue_command
from thoth.research.job_listing import jobShown, jobsListing
from thoth.research.models import JobKind, JobState
from thoth.research.study import Study
from thoth.train.benchmark.benchmark import Benchmark
from thoth.train.stop_flag import StopFlag
from toychase.toy import GAME
from toychase.toy_side import ToySide


@pytest.fixture
def study(tmp_path):
    with toyStudy(tmp_path) as opened:
        yield opened


def labels(jobs) -> list[str]:
    return [job.label for job in jobs]


def test_a_run_config_is_a_job_named_by_its_run_label_that_declares_its_budget(study):
    job = study.add(runTable("a"), description="the first")
    assert (job.label, job.kind, job.state, job.cost) == ("a", JobKind.run, JobState.waiting, 512)
    assert job.table == runTable("a") and job.description == "the first" and job.commit  # the commit it was added on
    assert labels(study.queue.jobs()) == ["a"]


def test_a_job_needs_a_label_of_its_own_and_the_studys_game(study):
    study.add(runTable("a"))
    with pytest.raises(ValueError, match="a is a job of the queue already"):
        study.add(runTable("a"))
    with pytest.raises(ValueError, match="a run job is named by its run-label"):
        study.add(runTable(""))
    with pytest.raises(ValueError, match="names its game, not 'tictactoe'"):
        study.add(runTable("b", game="tictactoe", side="cross"))


def test_a_job_whose_folder_an_earlier_job_left_is_refused(study):
    (study.setup.runsFolder / "b").mkdir(parents=True)
    with pytest.raises(ValueError, match="b: its folder .* is an earlier job's: another label, or delete it"):
        study.add(runTable("b"))


def test_a_job_that_starts_from_another_jobs_agent_waits_until_that_job_is_done(study):
    study.add(runTable("warm-up"))
    then = runTable("then")
    then["runner"]["start"] = portable(study.setup.runsFolder / "warm-up" / "last.pt")
    del then["runner"]["actor"]  # a checkpoint brings its own network
    assert study.add(then).waitingFor == ["warm-up"]
    assert labels(study.queue.startable()) == ["warm-up"]
    assert present(study.queue.claim("runner one")).label == "warm-up"
    assert study.queue.claim("runner one") is None  # "then" still waits
    study.queue.finish("warm-up", 512)
    assert present(study.queue.claim("runner one")).label == "then"


def test_a_job_naming_an_agent_no_job_makes_is_refused(study):
    table = runTable("then")
    table["training-opponents"] = [portable(study.setup.runsFolder / "nobody" / "last.pt")]
    with pytest.raises(ValueError, match="no job 'nobody' in the queue"):
        study.add(table)


def test_jobs_are_taken_in_the_order_they_were_added_and_next_moves_one_to_the_front(study):
    for label in ("first", "second", "third"):
        study.add(runTable(label))
    assert labels(study.queue.startable()) == ["first", "second", "third"]
    assert queue_command.nexted(study, argparse.Namespace(job="third")) == "third: the next to start"
    assert labels(study.queue.startable()) == ["third", "first", "second"]
    study.add(runTable("fourth"))
    assert labels(study.queue.startable()) == ["third", "first", "second", "fourth"]  # added at the end
    study.queue.claim("runner")
    with pytest.raises(ValueError, match="only a waiting job is moved to the front: third is running"):
        study.queue.toFront("third")


def test_two_runners_never_take_one_job(tmp_path, study):
    study.add(runTable("a"))
    with toyStudy(tmp_path) as other:  # another process's view of the same file
        assert study.queue.claimed("a", "runner one") and not other.queue.claimed("a", "runner two")
        assert other.queue.claim("runner two") is None
    job = study.queue.job("a")
    assert (job.state, job.runner) == (JobState.running, "runner one")


def cancel(study: Study, label: str) -> str:
    return queue_command.cancelled(study, argparse.Namespace(job=label))


def test_cancelling_a_waiting_job_removes_it_unless_another_job_waits_for_it(study):
    study.add(runTable("a"))
    study.add(runTable("then", extra={"training-opponents": [portable(study.setup.runsFolder / "a" / "last.pt")]}))
    with pytest.raises(ValueError, match="then wait for a: cancel them first"):
        cancel(study, "a")
    assert cancel(study, "then") == "then: removed"
    assert cancel(study, "a") == "a: removed" and study.queue.jobs() == []


def test_cancelling_a_running_job_raises_its_stop_flag_and_an_ended_one_is_refused(study):
    study.add(runTable("a"))
    study.queue.claim("runner")
    assert cancel(study, "a").startswith("a: stopping")
    assert StopFlag(study.setup.runsFolder / "a").raised and study.queue.job("a").state == JobState.running
    assert "running, stopping" in jobsListing(study, study.setup.ruler(1))
    study.queue.finish("a", 256)
    with pytest.raises(ValueError, match="only a waiting or running job is cancelled: a is done"):
        cancel(study, "a")


def test_the_list_shows_what_runs_what_waits_in_order_and_what_ended(study):
    doneJob(study, runTable("done"), decisions=500)
    study.add(runTable("later"))
    study.add(runTable("sooner"))
    study.queue.toFront("sooner")
    study.add(runTable("running"))
    study.queue.claimed("running", "runner")
    listing = jobsListing(study, study.setup.ruler(1)).splitlines()
    assert listing[0] == "toy's study, the benchmark's pool of log record 0: 500 decisions spent"
    assert [line.split()[0] for line in listing[2:]] == ["running", "sooner", "later", "done"]
    assert listing[5].split()[:4] == ["done", "run", "done", "500"] and listing[4].split()[3] == "(512)"


def test_show_says_one_job_in_full(study):
    study.add(runTable("c"), description="a change")
    shown = jobShown(study, study.setup.ruler(1), study.queue.job("c"))
    assert shown.startswith("c: a run job, waiting\n") and ": a change" in shown
    assert "evaluations (decisions: win rate): none yet" in shown
    assert 'its config:\n{\n "game": "toy"' in shown and '"run-label": "c"' in shown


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


def test_a_study_opens_from_its_constraints_and_its_benchmark_config_and_refuses_a_mistake_in_either_file():
    Benchmark.path("toy").parent.mkdir(parents=True)
    Benchmark.path("toy").write_text('[anchors]\nrunner = ["greedy"]\nchaser = ["random"]\n')
    writeConstraints(GAME)
    with Study.open("toy") as opened:
        assert opened.setup.folder == paths.STUDIES / "toy"
    writeConstraints(GAME, train="[runner.ppo]\nbudgte = 1\n")
    with pytest.raises(ValueError, match="train_constraints.toml: no such key: runner-ppo-budgte"):
        Study.open("toy")
    writeConstraints(GAME, league="rounds = 1\n")
    with pytest.raises(ValueError, match="league_constraints.toml: no such key: rounds"):
        Study.open("toy")


def test_clear_takes_every_job_and_attempt_away_and_keeps_their_folders(study):
    attempted(study, study.setup.ruler(1), "a", 0.6, ToySide.runner)
    study.add(runTable("b"))
    assert study.clear() == (2, 1)
    assert study.queue.jobs() == [] and study.log.attempts() == []
    assert (study.setup.runsFolder / "a").exists()  # an agent of it may be in the benchmark's pool


def test_clear_is_refused_while_a_job_runs(study):
    study.add(runTable("a"))
    study.queue.claim("runner")
    with pytest.raises(ValueError, match="a running: cancel them, and clear once they have ended"):
        study.clear()
    assert labels(study.queue.jobs()) == ["a"]
