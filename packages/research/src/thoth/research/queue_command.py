"""A study's queue of jobs (`uv run queue --game <game> ...`, `make queue
ARGS="--game <game> ..."`): what is asked for, apart from when, where and how
it runs (a runner takes the jobs: `make runner`). The study is the game's:
its harness packages/train/config/research/<game>.toml, its records
training/research/<game>/queue.sqlite.

    queue --game <game> add <config> [<config> ...] [--priority <p>] [--parent <label>] [--change "<text>"]
    queue --game <game> list                  every job: label, state, priority, decisions, benchmark score
    queue --game <game> show <job>            one job in full
    queue --game <game> log [<population>]    the attempts the keep rule judged: kept or discarded
    queue --game <game> promote|demote|remove <job>     a waiting job
    queue --game <game> release <job>         a running job whose runner died, back to waiting
    queue --game <game> stop <job>            a running job ended cleanly, done with what it produced

A job is a run config or a league config, exactly as written for `make
train` or `make league`; its label (a run's run-label, a league's name)
names it and its folder (runs/<label>/, leagues/<label>/). A run job's
length (budget, patience, eval-every, eval-games) is the harness's; a job
that names another's agent (training/research/<game>/runs/<label>/last.pt)
waits until that one is done.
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
from thoth.research.runner_settings import RunnerSettings
from thoth.research.study import Study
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
    add = actions.add_parser("add", help="jobs, in order, from their config files")
    add.add_argument("configs", nargs="+", type=Path, help="run or league config files")
    add.add_argument("--priority", type=int, default=0, help="higher runs first (then the oldest)")
    add.add_argument("--parent", default=None, help="the job whose recipe these start from, by label")
    add.add_argument("--change", default=None, help="what these change from it, in a few words")
    actions.add_parser("list", help="every job")
    logs = actions.add_parser("log", help="the keep rule's attempts, kept or discarded")
    logs.add_argument("population", nargs="?", default=None, help="one population's (a side), or every one's")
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
        job = study.add(table, priority=args.priority, parent=args.parent, change=args.change)
        waits = f", waits for {', '.join(job.waitingFor)}" if job.waitingFor else ""
        lines.append(f"added {job.label}: a {job.kind.value} of {job.cost:,} decisions, priority {job.priority}{waits}")
    return "\n".join(lines)


def listed(study: Study, args: argparse.Namespace) -> str:
    return jobsListing(study, study.setup.ruler(RunnerSettings.workers))


def shown(study: Study, args: argparse.Namespace) -> str:
    return jobShown(study, study.setup.ruler(RunnerSettings.workers), study.queue.job(args.job))


def logged(study: Study, args: argparse.Namespace) -> str:
    return logListing(study, args.population)


def promoted(study: Study, args: argparse.Namespace) -> str:
    return f"{args.job}: priority {study.queue.reprioritised(args.job, 1)}"


def demoted(study: Study, args: argparse.Namespace) -> str:
    return f"{args.job}: priority {study.queue.reprioritised(args.job, -1)}"


def removed(study: Study, args: argparse.Namespace) -> str:
    named = [job.label for job in study.queue.jobs() if args.job in job.waitingFor]
    if named:
        raise ValueError(f"{', '.join(named)} wait for {args.job}: remove them first")
    study.queue.remove(args.job)
    return f"{args.job}: removed"


def released(study: Study, args: argparse.Namespace) -> str:
    study.queue.release(args.job)
    return f"{args.job}: waiting again; a runner starts it again"


def stopped(study: Study, args: argparse.Namespace) -> str:
    job = study.queue.job(args.job)
    if job.state != JobState.running:
        raise ValueError(f"only a running job is stopped: {job.label} is {job.state.value}")
    StopFlag(JOB_TYPES[job.kind].folder(study.setup, job.label)).raiseFlag()
    return f"{job.label}: stopping (a run at its next evaluation, a league after its generation)"


JOB_ACTIONS = {
    "show": "one job in full",
    "promote": "a waiting job one priority up",
    "demote": "a waiting job one priority down",
    "remove": "a waiting job out of the queue",
    "release": "a running job whose runner died, back to waiting",
    "stop": "a running job ended cleanly, done with what it produced",
}
ACTIONS: dict[str, Callable[[Study, argparse.Namespace], str]] = {
    "add": added,
    "list": listed,
    "show": shown,
    "log": logged,
    "promote": promoted,
    "demote": demoted,
    "remove": removed,
    "release": released,
    "stop": stopped,
}


if __name__ == "__main__":
    main()
