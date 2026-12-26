import logging
import time
from collections.abc import Callable

from thoth.research.job_launcher import JobLauncher, LaunchedJob
from thoth.research.job_types import JOB_TYPES
from thoth.research.models import JobState
from thoth.research.process_launcher import errorOf, launchProcess
from thoth.research.runner_process import RunnerProcess
from thoth.research.runner_settings import RunnerSettings
from thoth.research.study import Study
from thoth.train.stop_flag import StopFlag

log = logging.getLogger(__name__)

POLL_SECONDS = 5  # how often a runner looks whether a job has ended or one can start
SECONDS_A_MINUTE = 60


class Runner:
    """Takes a study's jobs as they come: claims the next one on the board
    (atomically: two runners never take one job) whenever it runs fewer than
    `parallel`, even while others run, starts it under the study's
    constraints as they are then (each in a process of its own), and when one
    ends records it, done with the decisions it trained or failed with its
    error, and nothing more: what to make of a result is its caller's. As it
    starts, it returns to waiting the running jobs whose runner's process is
    gone. It ends once nothing has run or could start for `wait` minutes (0:
    as soon as nothing runs and no job can start: every job done or failed, or
    waiting for one that failed)."""

    def __init__(
        self,
        study: Study,
        settings: RunnerSettings,
        launch: JobLauncher = launchProcess,
        pause: Callable[[float], None] = time.sleep,
    ):
        self.study, self.settings, self.launch, self.pause = study, settings, launch, pause
        self.name = RunnerProcess.current().text

    def run(self) -> int:
        """The jobs it can take, taken as they come (the gone runners' jobs first); how many ended."""
        self.returnOrphans()
        running: dict[str, LaunchedJob] = {}
        ended, idle = 0, 0
        while True:
            self.startJobs(running)
            if running:
                idle = 0
            elif idle >= self.settings.wait * SECONDS_A_MINUTE:
                log.info(f"runner {self.name}: no job can start, {ended} ended")
                return ended
            justEnded = self.recordEnded(running)
            ended += justEnded
            if justEnded:
                continue  # a slot is free: another job may start at once
            self.pause(POLL_SECONDS)
            idle += 0 if running else POLL_SECONDS

    def startJobs(self, running: dict[str, LaunchedJob]) -> None:
        """Jobs claimed and started until `parallel` run or none can start."""
        while len(running) < self.settings.parallel:
            job = self.study.queue.claim(self.name)
            if job is None:
                return
            try:
                job = self.study.start(job)
            except ValueError as e:
                self.study.queue.fail(job.label, f"under the study's constraints: {e}")
                log.info(f"{job.label}: failed to start under the study's constraints: {e}")
                continue
            log.info(f"{job.label}: started, a {job.kind.value} of {job.cost:,} decisions")
            running[job.label] = self.launch(self.study, job)

    def recordEnded(self, running: dict[str, LaunchedJob]) -> int:
        """The jobs that have ended recorded and taken off `running`; how many."""
        codes = {label: process.poll() for label, process in running.items()}
        ended = {label: code for label, code in codes.items() if code is not None}
        for label, code in ended.items():
            del running[label]
            self.record(label, code)
        return len(ended)

    def record(self, label: str, code: int) -> None:
        """An ended job recorded: done, with the decisions it trained, or failed, with its error."""
        job = self.study.queue.job(label)
        jobType, setup = JOB_TYPES[job.kind], self.study.setup
        StopFlag(jobType.folder(setup, label)).lower()
        if code != 0:
            self.study.queue.fail(label, errorOf(self.study, job))
            log.info(f"{label}: failed (exit code {code}); its log: {jobType.folder(setup, label)}")
            return
        self.study.queue.finish(label, jobType.decisions(setup, job))
        log.info(f"{label}: done")

    def returnOrphans(self) -> None:
        """The running jobs whose runner's process is gone, waiting again, to
        be started again. One a runner on another host claimed stays running:
        its process can't be looked for from here."""
        for job in self.study.queue.jobs():
            if job.state != JobState.running or job.runner is None:
                continue
            claimant = RunnerProcess.parse(job.runner)
            if not claimant.onThisHost:
                log.info(f"{job.label}: claimed by a runner on {claimant.host}, left running")
            elif claimant.gone:
                self.study.queue.returned(job.label)
                log.info(f"{job.label}: its runner {job.runner} is gone: waiting again")
