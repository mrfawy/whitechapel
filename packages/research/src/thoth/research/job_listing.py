"""The board's jobs in words: every job in a line (`queue list`), one in full (`queue show`)."""

import json

from thoth.research.job_types import JOB_TYPES
from thoth.research.models import Job, JobState
from thoth.research.study import Study
from thoth.telemetry.text_table import aligned
from thoth.train.stop_flag import StopFlag

HEADER = ["job", "kind", "state", "decisions"]


def jobsListing(study: Study) -> str:
    """Every job, as the board lists them (what runs, what waits in the order
    it is taken, what ended): its label, kind, state and decisions (declared,
    in brackets, until it ends)."""
    title = f"{study.setup.game.name}'s study: {study.queue.spent():,} decisions spent"
    rows = [HEADER] + [_row(study, job) for job in study.queue.board()]
    return "\n".join([title, *aligned(rows)])


def _row(study: Study, job: Job) -> list[str]:
    decisions = f"({declaredCost(job)})" if job.decisions is None else f"{job.decisions:,}"
    return [job.label, job.kind.value, stateOf(study, job), decisions]


def declaredCost(job: Job) -> str:
    """The cost the job declares, in what its kind counts (a run's whole, a league's a generation's)."""
    return f"{job.cost:,}{JOB_TYPES[job.kind].costUnit}"


def stateOf(study: Study, job: Job) -> str:
    """Its state, with the jobs a waiting one waits for and a running one's stop request."""
    if job.state == JobState.waiting and job.waitingFor:
        return f"waiting for {', '.join(job.waitingFor)}"
    if job.state == JobState.running and StopFlag(JOB_TYPES[job.kind].folder(study.setup, job.label)).raised:
        return "running, stopping"
    return job.state.value


def jobShown(study: Study, job: Job) -> str:
    """The job in full: its state, its description, its decisions, its
    results in brief, the agents it produced, a failure's error, and its
    config (once it started, the one it ran with, the constraints laid over it)."""
    jobType = JOB_TYPES[job.kind]
    lines = [
        f"{job.label}: a {job.kind.value} job, {stateOf(study, job)}",
        f"added {job.added:%Y-%m-%d %H:%M} on commit {job.commitText}"
        + (f": {job.description}" if job.description else ""),
        f"decisions: {'none yet' if job.decisions is None else f'{job.decisions:,}'} (declared {declaredCost(job)})",
        f"its folder: {jobType.folder(study.setup, job.label)}",
        *jobType.brief(study.setup, job),
        f"its agents: {_agents(study, job)}",
    ]
    if job.error:
        lines += ["its error:", job.error]
    config = "its config:" if job.started is None else "its config, as it ran:"
    return "\n".join([*lines, config, json.dumps(job.table, indent=1)])


def _agents(study: Study, job: Job) -> str:
    """The agents a done job produced, each with its population (what a benchmark measures)."""
    if job.state != JobState.done:
        return "none yet"
    agents = JOB_TYPES[job.kind].agents(study.setup, job)
    return "; ".join(f"{side.value} {agent}" for side, agent in agents) or "none"
