"""A study's board of jobs (`uv run queue --game <game> ...`, `make queue
ARGS="--game <game> ..."`): what is asked for, apart from when, where and how
it runs (a runner takes the jobs: `make runner`). The study is the game's:
its constraints packages/research/config/<game>/, its records
training/research/<game>/queue.sqlite.

    queue --game <game> add <config> [<config> ...] [--description "<text>"]   at the end
    queue --game <game> next <job>            a waiting job to the front
    queue --game <game> cancel <job>          a waiting job removed; a running one stopped cleanly
    queue --game <game> list                  what runs, what waits (in order), what ended, their scores
    queue --game <game> show <job>            one job in full
    queue --game <game> log [<population>]    the attempts the keep rule judged: kept or discarded
    queue --game <game> clear                 every job and attempt gone (none running), their folders kept

A job is a run config or a league config, exactly as written for `make
train` or `make league`; its label (a run's run-label, a league's name)
names it and its folder (runs/<label>/, leagues/<label>/). A job runs with
the study's constraints of its kind laid over its config
(train_constraints.toml, league_constraints.toml), and records the config it
ran with; a job that names another's agent
(training/research/<game>/runs/<label>/last.pt) waits until that one is done.
"""

import argparse
import logging
import tomllib
from collections.abc import Callable
from pathlib import Path

from thoth.research.job_listing import jobShown, jobsListing
from thoth.research.job_types import JOB_TYPES
from thoth.research.log_listing import logListing
from thoth.research.models import JobState
from thoth.research.study import Study
from thoth.train.benchmark.ruler_settings import RulerSettings
from thoth.train.console import logToConsole
from thoth.train.stop_flag import StopFlag


def main(argv: list[str] | None = None) -> None:
    logToConsole()
    logging.getLogger("thoth.research").setLevel(logging.INFO)
    args = commandParser().parse_args(argv)
    try:
        with Study.open(args.game) as study:
            print(ACTIONS[args.action](study, args))
    except ValueError as e:
        raise SystemExit(str(e)) from e


def commandParser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--game", required=True, help="the study's game, by the name it registers")
    actions = parser.add_subparsers(dest="action", required=True)
    add = actions.add_parser("add", help="jobs, in order, at the end of the board, from their config files")
    add.add_argument("configs", nargs="+", type=Path, help="run or league config files")
    add.add_argument("--description", default=None, help="what these try, in a few words")
    actions.add_parser("list", help="every job: what runs, what waits (in order), what ended")
    logs = actions.add_parser("log", help="the keep rule's attempts, kept or discarded")
    logs.add_argument("population", nargs="?", default=None, help="one population's (a side), or every one's")
    actions.add_parser("clear", help="every job and attempt gone (none may be running); their folders stay")
    for action, helpText in JOB_ACTIONS.items():
        actions.add_parser(action, help=helpText).add_argument("job", help="the job's label")
    return parser


def added(study: Study, args: argparse.Namespace) -> str:
    lines = []
    for config in args.configs:
        try:
            table = tomllib.loads(config.read_text())
        except (OSError, tomllib.TOMLDecodeError) as e:
            raise ValueError(f"{config}: {e}") from e
        job = study.add(table, description=args.description)
        waits = f", waits for {', '.join(job.waitingFor)}" if job.waitingFor else ""
        lines.append(f"added {job.label}: a {job.kind.value} of {job.cost:,} decisions{waits}")
    return "\n".join(lines)


def nexted(study: Study, args: argparse.Namespace) -> str:
    study.queue.toFront(args.job)
    return f"{args.job}: the next to start"


def cancelled(study: Study, args: argparse.Namespace) -> str:
    """A waiting job off the board (not one another job waits for); a running
    one stopped cleanly through its stop flag, done with what it produced."""
    job = study.queue.job(args.job)
    if job.state == JobState.running:
        StopFlag(JOB_TYPES[job.kind].folder(study.setup, job.label)).raiseFlag()
        return f"{job.label}: stopping (a run at its next evaluation, a league after its generation), then judged"
    if job.state != JobState.waiting:
        raise ValueError(f"only a waiting or running job is cancelled: {job.label} is {job.state.value}")
    waiters = [other.label for other in study.queue.jobs() if job.label in other.waitingFor]
    if waiters:
        raise ValueError(f"{', '.join(waiters)} wait for {job.label}: cancel them first")
    study.queue.remove(job.label)
    return f"{job.label}: removed"


def listed(study: Study, args: argparse.Namespace) -> str:
    return jobsListing(study, study.setup.ruler(RulerSettings.workers))


def shown(study: Study, args: argparse.Namespace) -> str:
    return jobShown(study, study.setup.ruler(RulerSettings.workers), study.queue.job(args.job))


def logged(study: Study, args: argparse.Namespace) -> str:
    return logListing(study, args.population)


def cleared(study: Study, args: argparse.Namespace) -> str:
    jobs, attempts = study.clear()
    return f"cleared {jobs} jobs and {attempts} attempts; their folders stay in {study.setup.folder}"


JOB_ACTIONS = {
    "next": "a waiting job to the front of the board",
    "cancel": "a waiting job removed; a running one stopped cleanly, done with what it produced",
    "show": "one job in full",
}
ACTIONS: dict[str, Callable[[Study, argparse.Namespace], str]] = {
    "add": added,
    "next": nexted,
    "cancel": cancelled,
    "list": listed,
    "show": shown,
    "log": logged,
    "clear": cleared,
}


if __name__ == "__main__":
    main()
