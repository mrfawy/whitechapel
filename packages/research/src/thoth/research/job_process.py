"""One job of a study, in the process a runner started for it
(process_launcher.py): its config under the study's constraints as they are
now, checked with the code as it is now, then its run or its league, as its
kind runs it."""

import argparse
import logging

from thoth.research.job_types import JOB_TYPES
from thoth.research.models import Job
from thoth.research.study import Study
from thoth.train.console import logToConsole


def main(argv: list[str] | None = None) -> None:
    logToConsole()
    logging.getLogger("thoth.research").setLevel(logging.INFO)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--game", required=True, help="the study's game")
    parser.add_argument("--job", required=True, help="the job's label")
    args = parser.parse_args(argv)
    try:
        with Study.open(args.game) as study:
            execute(study, study.queue.job(args.job))
    except ValueError as e:
        raise SystemExit(str(e)) from e


def execute(study: Study, job: Job) -> None:
    """The claimed job started (its config under the constraints, recorded), then run as its kind runs it."""
    JOB_TYPES[job.kind].execute(study.setup, started(study, job))


def started(study: Study, job: Job) -> Job:
    """The claimed job under the study's constraints as they are now (ones that make it wrong: ValueError)."""
    try:
        return study.start(job)
    except ValueError as e:
        raise ValueError(f"under the study's constraints: {e}") from e


if __name__ == "__main__":
    main()
