"""The queue's jobs in words: every job in a line (`queue list`), one in full (`queue show`)."""

import json

from thoth.research.job_types import JOB_TYPES
from thoth.research.models import Job, JobState
from thoth.research.study import Study
from thoth.telemetry.text_table import aligned
from thoth.train.benchmark.benchmark_ruler import BenchmarkRuler
from thoth.train.benchmark.benchmark_score import percent
from thoth.train.stop_flag import StopFlag

HEADER = ["job", "kind", "state", "priority", "decisions", "benchmark"]


def jobsListing(study: Study, ruler: BenchmarkRuler) -> str:
    """Every job: its label, kind, state, priority, decisions (declared, in
    brackets, until it ends) and its agents' benchmark scores, if measured."""
    setup = study.setup
    budget = f" of {setup.harness.totalBudget:,}" if setup.harness.totalBudget else ""
    spent = f"{study.queue.spent():,}{budget} decisions spent"
    title = f"{setup.game.name}'s study, benchmark v{setup.benchmark.version}: {spent}"
    rows = [HEADER] + [_row(study, ruler, job) for job in study.queue.jobs()]
    return "\n".join([title, *aligned(rows)])


def _row(study: Study, ruler: BenchmarkRuler, job: Job) -> list[str]:
    decisions = f"({job.cost:,})" if job.decisions is None else f"{job.decisions:,}"
    return [job.label, job.kind.value, stateOf(study, job), str(job.priority), decisions, scoresOf(study, ruler, job)]


def stateOf(study: Study, job: Job) -> str:
    """Its state, with the jobs a waiting one waits for and a running one's stop request."""
    if job.state == JobState.waiting and job.waitingFor:
        return f"waiting for {', '.join(job.waitingFor)}"
    if job.state == JobState.running and StopFlag(JOB_TYPES[job.kind].folder(study.setup, job.label)).raised:
        return "running, stopping"
    return job.state.value


def scoresOf(study: Study, ruler: BenchmarkRuler, job: Job) -> str:
    """Its agents' scores on the study's benchmark, where they have been measured."""
    if job.state != JobState.done:
        return "-"
    scores = [(side, ruler.cached(agent, side)) for side, agent in JOB_TYPES[job.kind].agents(study.setup, job)]
    return "; ".join(f"{side.value} {percent(score.estimate())}" for side, score in scores if score) or "-"


def jobShown(study: Study, ruler: BenchmarkRuler, job: Job) -> str:
    """The job in full: its state, where it came from, its decisions, its
    results in brief, its benchmark scores, a failure's error, its config."""
    jobType = JOB_TYPES[job.kind]
    lines = [
        f"{job.label}: a {job.kind.value} job, {stateOf(study, job)}, priority {job.priority}",
        f"added {job.added:%Y-%m-%d %H:%M} on commit {job.commitText}"
        + (f", from {job.parent}" if job.parent else "")
        + (f": {job.change}" if job.change else ""),
        f"decisions: {'none yet' if job.decisions is None else f'{job.decisions:,}'} (declared {job.cost:,})",
        f"its folder: {jobType.folder(study.setup, job.label)}",
        *jobType.brief(study.setup, job),
        f"benchmark v{ruler.benchmark.version}: {_scoreLines(study, ruler, job)}",
    ]
    if job.error:
        lines += ["its error:", job.error]
    return "\n".join([*lines, "its config:", json.dumps(job.table, indent=1)])


def _scoreLines(study: Study, ruler: BenchmarkRuler, job: Job) -> str:
    if job.state != JobState.done:
        return "not measured"
    scores = [(side, ruler.cached(agent, side)) for side, agent in JOB_TYPES[job.kind].agents(study.setup, job)]
    return "; ".join(f"{side.value} {score.line()}" for side, score in scores if score) or "not measured"
