import logging
import time

from thoth.research.job_launcher import JobLauncher, LaunchedJob
from thoth.research.job_types import JOB_TYPES
from thoth.research.judge import Judge
from thoth.research.models import Job, JobState
from thoth.research.process_launcher import errorOf, launchProcess
from thoth.research.runner_process import RunnerProcess
from thoth.research.runner_settings import RunnerSettings
from thoth.research.study import Study
from thoth.train.stop_flag import StopFlag

log = logging.getLogger(__name__)

POLL_SECONDS = 5  # how often a runner looks whether a job has ended


class Runner:
    """Takes a study's jobs until none can start: claims the next one on the
    board (atomically: two runners never take one job), starts it under the
    study's constraints as they are then (each in a process of its own,
    `parallel` at a time), and when one ends records it, done with the
    decisions it trained or failed with its error; a done job's agents are
    judged by the keep rule and logged (Judge), and what its kind does after
    that follows (a league's picks go to the benchmark's showdown). As it
    starts, it returns to waiting the running jobs whose runner's process is
    gone, and judges the done jobs a gone runner left unjudged. It ends once
    nothing runs and no job can start: every job done or failed, or waiting
    for one that failed."""

    def __init__(self, study: Study, settings: RunnerSettings, launch: JobLauncher = launchProcess):
        self.study, self.settings, self.launch = study, settings, launch
        self.name = RunnerProcess.current().text

    def run(self) -> int:
        """The jobs it can take, taken (the gone runners' jobs first); how many ended."""
        self.returnOrphans()
        self.judgeUnjudged()
        running: dict[str, LaunchedJob] = {}
        ended = 0
        while True:
            self.startJobs(running)
            if not running:
                log.info(f"runner {self.name}: no job can start, {ended} ended")
                return ended
            for label, code in self.endedJobs(running).items():
                del running[label]
                self.record(label, code)
                ended += 1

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

    @staticmethod
    def endedJobs(running: dict[str, LaunchedJob]) -> dict[str, int]:
        """The jobs that have ended, by label, with their exit codes, once at least one has."""
        while True:
            codes = {label: process.poll() for label, process in running.items()}
            ended = {label: code for label, code in codes.items() if code is not None}
            if ended:
                return ended
            time.sleep(POLL_SECONDS)

    def record(self, label: str, code: int) -> None:
        """An ended job recorded; a done one judged."""
        job = self.study.queue.job(label)
        jobType, setup = JOB_TYPES[job.kind], self.study.setup
        StopFlag(jobType.folder(setup, label)).lower()
        if code != 0:
            self.study.queue.fail(label, errorOf(self.study, job))
            log.info(f"{label}: failed (exit code {code}); its log: {jobType.folder(setup, label)}")
            return
        self.study.queue.finish(label, jobType.decisions(setup, job))
        log.info(f"{label}: done")
        self.judge(job)

    def judge(self, job: Job) -> None:
        """A done job's agents judged and logged on the benchmark's active pool
        as it is now, then what its kind does after that."""
        ruler = self.study.setup.ruler(self.settings.workers)
        Judge(self.study, ruler).judged(job)
        JOB_TYPES[job.kind].afterJudged(self.study.setup, job, ruler)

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

    def judgeUnjudged(self) -> None:
        """The done jobs with no attempt in the log judged, in order: a runner
        that died after recording a job done, before judging it, leaves it to
        the next."""
        judged = {attempt.jobId for attempt in self.study.log.attempts()}
        for job in self.study.queue.jobs():
            if job.state == JobState.done and job.id not in judged:
                log.info(f"{job.label}: done, not judged yet")
                self.judge(job)
