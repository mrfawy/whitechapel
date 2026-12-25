from typing import Protocol

from thoth.research.models import Job
from thoth.research.study import Study


class LaunchedJob(Protocol):
    """A job started by a launcher: its exit code once it has ended (0: done), None while it runs."""

    def poll(self) -> int | None: ...


class JobLauncher(Protocol):
    """What starts a claimed job for a runner: process_launcher.launchProcess,
    each job in a process of its own, or a stand-in in tests."""

    def __call__(self, study: Study, job: Job, /) -> LaunchedJob: ...
