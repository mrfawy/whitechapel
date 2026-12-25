"""The runner (research/runner.py): a job that fails is recorded with its
error and judged by no one, the jobs waiting for it never start, and the
runner ends once none can; a stopped job's flag is lowered once it ends."""

import pytest

from packages.research.tests.study_parts import doneJob, runTable, scored, toyStudy
from thoth.agents.paths import portable
from thoth.research.models import Job, JobState
from thoth.research.process_launcher import jobLog
from thoth.research.runner import Runner
from thoth.research.runner_settings import RunnerSettings
from thoth.research.study import Study
from thoth.train.stop_flag import StopFlag
from toychase.toy_side import ToySide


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
    assert Runner(study, RunnerSettings(parallel=2, workers=1), launcher).run() == 1
    broken = study.queue.job("broken")
    assert launcher.started == ["broken"] and broken.state == JobState.failed
    assert broken.error is not None and broken.error.endswith("ValueError: the run went wrong")
    assert study.queue.job("then").state == JobState.waiting and study.log.attempts() == []
    assert not StopFlag(study.setup.runsFolder / "broken").raised  # lowered once the job ended


def test_a_runner_with_nothing_to_start_ends_at_once(study):
    assert Runner(study, RunnerSettings(), Failing()).run() == 0


def test_a_done_job_a_dead_runner_left_unjudged_is_judged_by_the_next(study):
    job = doneJob(study, runTable("left"))  # recorded done, its runner gone before judging it
    scored(study.setup.ruler(1), portable(study.setup.runsFolder / "left" / "last.pt"), ToySide.runner, 0.5)
    Runner(study, RunnerSettings(workers=1), Failing()).run()
    assert [attempt.jobId for attempt in study.log.attempts()] == [job.id]
    Runner(study, RunnerSettings(workers=1), Failing()).run()
    assert len(study.log.attempts()) == 1  # judged once
