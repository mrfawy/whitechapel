"""The runner (research/runner.py): a job that fails is recorded with its
error, the jobs waiting for it never start, and the
runner ends once none can, or after its wait; a job added while others run
starts in a free slot; a stopped job's flag is lowered once it ends; a
job whose runner is gone is returned to waiting by the next runner to start."""

import socket
import subprocess
import sys
from collections.abc import Callable

import pytest

from packages.research.tests.study_parts import runTable, toyStudy, writeConstraints
from thoth.agents.paths import portable
from thoth.research.models import Job, JobState
from thoth.research.process_launcher import jobLog
from thoth.research.runner import POLL_SECONDS, Runner
from thoth.research.runner_process import RunnerProcess
from thoth.research.runner_settings import RunnerSettings
from thoth.research.study import Study
from thoth.train.stop_flag import StopFlag
from toychase.toy import GAME


class Failing:
    """Each job fails at once, leaving a line in its log."""

    def __init__(self):
        self.started: list[str] = []

    def __call__(self, study: Study, job: Job):
        self.started.append(job.label)
        path = jobLog(study, job)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("Traceback ...\nValueError: the run went wrong\n")
        StopFlag(path.parent).raiseFlag()
        return Ended(1)


class Ended:
    def __init__(self, code: int):
        self.code = code

    def poll(self) -> int:
        return self.code


@pytest.fixture
def study(tmp_path):
    with toyStudy(tmp_path) as opened:
        yield opened


def test_a_failed_job_keeps_its_error_and_the_jobs_waiting_for_it_never_start(study):
    study.add(runTable("broken"))
    study.add(runTable("then", extra={"training-opponents": [portable(study.setup.runsFolder / "broken" / "last.pt")]}))
    launcher = Failing()
    assert Runner(study, RunnerSettings(parallel=2), launcher).run() == 1
    broken = study.queue.job("broken")
    assert launcher.started == ["broken"] and broken.state == JobState.failed
    assert broken.error is not None and broken.error.endswith("ValueError: the run went wrong")
    assert study.queue.job("then").state == JobState.waiting
    assert not StopFlag(study.setup.runsFolder / "broken").raised  # lowered once the job ended


def test_a_runner_with_nothing_to_start_ends_at_once(study):
    assert Runner(study, RunnerSettings(), Failing()).run() == 0


class Lasting:
    """Each job runs until `endAll()`, then fails (no log needed)."""

    def __init__(self):
        self.started: list[str] = []
        self.processes: list[Running] = []

    def __call__(self, study: Study, job: Job):
        self.started.append(job.label)
        self.processes.append(Running())
        return self.processes[-1]

    def endAll(self) -> None:
        for process in self.processes:
            process.code = 1


class Running:
    def __init__(self):
        self.code: int | None = None

    def poll(self) -> int | None:
        return self.code


class Clock:
    """A runner's pause, as a script of what happens while it waits: `then[n]` after its n-th pause."""

    def __init__(self, then: dict[int, Callable[[], None]]):
        self.then, self.pauses, self.seconds = then, 0, 0.0

    def __call__(self, seconds: float) -> None:
        self.pauses += 1
        self.seconds += seconds
        self.then.get(self.pauses, lambda: None)()


def test_a_job_added_while_another_runs_starts_in_the_free_slot_without_waiting_for_it(study):
    study.add(runTable("first"))
    launcher = Lasting()
    startedWhileFirstRan: list[str] = []

    def snapshot():
        startedWhileFirstRan.extend(launcher.started)
        launcher.endAll()

    clock = Clock({1: lambda: study.add(runTable("later")), 2: snapshot})
    assert Runner(study, RunnerSettings(parallel=2), launcher, clock).run() == 2
    assert startedWhileFirstRan == ["first", "later"]


def test_a_waiting_runner_takes_a_job_added_while_it_waits_and_ends_once_its_wait_is_over(study):
    launcher = Failing()
    clock = Clock({3: lambda: study.add(runTable("late"))})
    assert Runner(study, RunnerSettings(wait=1), launcher, clock).run() == 1
    assert launcher.started == ["late"]
    assert clock.seconds == 3 * POLL_SECONDS + 60  # a minute of nothing to run after "late" ended


def goneProcess() -> str:
    """A runner's process on this host that has ended, as a job records it."""
    process = subprocess.Popen([sys.executable, "--version"], stdout=subprocess.DEVNULL)
    process.wait()
    return f"{socket.gethostname()}:{process.pid}"


def test_a_job_whose_runner_is_gone_is_returned_to_waiting_and_started_again_by_the_next_runner(study):
    for label in ("orphan", "alive", "elsewhere"):
        study.add(runTable(label))
    study.queue.claimed("orphan", goneProcess())
    study.queue.claimed("alive", RunnerProcess.current().text)  # a runner still running here
    study.queue.claimed("elsewhere", "another-host:1")  # a process this host can't look for
    launcher = Failing()
    Runner(study, RunnerSettings(), launcher).run()
    assert launcher.started == ["orphan"] and study.queue.job("orphan").state == JobState.failed
    assert [study.queue.job(label).state for label in ("alive", "elsewhere")] == [JobState.running] * 2


def test_a_job_the_constraints_make_wrong_fails_as_it_starts(study):
    study.add(runTable("a", extra={"training-opponents": ["greedy"]}))
    writeConstraints(GAME, train='opponent = "random"\n')  # written after it was added: the job can't have both
    launcher = Failing()
    Runner(study, RunnerSettings(), launcher).run()
    job = study.queue.job("a")
    assert launcher.started == [] and job.state == JobState.failed
    assert job.error is not None and job.error.startswith("under the study's constraints: ")
