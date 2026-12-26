"""A job in a process of its own (job_process.py), as `make train` or `make
league` would run its config, its console output in its folder's job.log:
the process ends with the job, an error in it ends only the job, and its
memory goes with it."""

import os
import subprocess
import sys
from pathlib import Path

from thoth.research.job_types import JOB_TYPES
from thoth.research.models import Job
from thoth.research.study import Study

JOB_LOG = "job.log"  # in a job's folder: its process's console output
JOB_MODULE = "thoth.research.job_process"
ERROR_LINES = 20  # the end of a failed job's log kept as its error


def jobLog(study: Study, job: Job) -> Path:
    """Where the job's process writes its console output."""
    return JOB_TYPES[job.kind].folder(study.setup, job.label) / JOB_LOG


def launchProcess(study: Study, job: Job) -> subprocess.Popen:
    """The job started in a new process, of the study's game, its output to its log."""
    path = jobLog(study, job)
    path.parent.mkdir(parents=True, exist_ok=True)
    command = [sys.executable, "-u", "-m", JOB_MODULE, "--game", study.setup.game.name, "--job", job.label]
    with path.open("a") as output:  # the process keeps its own copy of the file
        return subprocess.Popen(
            command, stdout=output, stderr=subprocess.STDOUT, env=os.environ | {"PYTHONHASHSEED": "0"}
        )


def errorOf(study: Study, job: Job) -> str:
    """A failed job's error: the end of its log."""
    path = jobLog(study, job)
    if not path.exists():
        return "no log"
    return "\n".join(path.read_text().splitlines()[-ERROR_LINES:])
