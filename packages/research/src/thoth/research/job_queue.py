import json
from datetime import datetime
from typing import Any, cast

from sqlalchemy import CursorResult, Engine, delete, func, select, update
from sqlalchemy.orm import Session

from thoth.research.models import Job, JobState

BOARD_ORDER = {JobState.running: 0, JobState.waiting: 1, JobState.done: 2, JobState.failed: 2}  # as the board lists


class JobQueue:
    """A study's board of jobs and their states, in its sqlite file: each
    call one session and one transaction, so several runners and the `queue`
    command share the file, each seeing what the others wrote. Waiting jobs
    are taken in the board's order, by their place: a job is added after
    every other, and `toFront` puts a waiting one before every other. A
    runner's claim is one conditional update, so two runners never take the
    same job."""

    def __init__(self, engine: Engine):
        self.engine = engine

    def add(self, job: Job) -> Job:
        """The job, at the end of the board."""
        with Session(self.engine, expire_on_commit=False) as session:
            job.place = (session.scalar(select(func.max(Job.place))) or 0) + 1
            session.add(job)
            session.commit()
        return job

    def jobs(self) -> list[Job]:
        """Every job, in the order they were added."""
        with Session(self.engine) as session:
            return list(session.scalars(select(Job).order_by(Job.id)))

    def board(self) -> list[Job]:
        """Every job as the board lists them: what runs, what waits (in the order it is taken), what ended."""
        return sorted(self.jobs(), key=lambda job: (BOARD_ORDER[job.state], job.place, job.id))

    def find(self, label: str) -> Job | None:
        with Session(self.engine) as session:
            return session.scalars(select(Job).where(Job.label == label)).first()

    def job(self, label: str) -> Job:
        """The job of this label (none: ValueError)."""
        job = self.find(label)
        if job is None:
            raise ValueError(f"no job {label!r} in the queue")
        return job

    def startable(self) -> list[Job]:
        """The waiting jobs whose named jobs are all done, in the order a runner takes them."""
        done = {job.label for job in self.jobs() if job.state == JobState.done}
        with Session(self.engine) as session:
            waiting = select(Job).where(Job.state == JobState.waiting).order_by(Job.place, Job.id)
            return [job for job in session.scalars(waiting) if set(job.waitingFor) <= done]

    def claim(self, runner: str) -> Job | None:
        """The next startable job, now running and `runner`'s; None when none can start."""
        for job in self.startable():
            if self.claimed(job.label, runner):
                return self.job(job.label)
        return None

    def claimed(self, label: str, runner: str) -> bool:
        """Whether `runner` took the job: only one claim of a waiting job succeeds."""
        claim = (
            update(Job)
            .where(Job.label == label, Job.state == JobState.waiting)
            .values(state=JobState.running, runner=runner, started=datetime.now())
        )
        with Session(self.engine) as session:
            # an update's result is a cursor's, which counts the rows it changed
            taken = cast(CursorResult, session.execute(claim)).rowcount == 1
            session.commit()
        return taken

    def started(self, label: str, table: dict[str, Any], cost: int) -> None:
        """A claimed job's config as it runs, and its cost."""
        self._set(label, config=json.dumps(table), cost=cost)

    def finish(self, label: str, decisions: int) -> None:
        self._set(label, state=JobState.done, decisions=decisions, finished=datetime.now())

    def fail(self, label: str, error: str) -> None:
        self._set(label, state=JobState.failed, error=error, finished=datetime.now())

    def returned(self, label: str) -> None:
        """A running job whose runner is gone, waiting again."""
        self._inState(label, JobState.running, "returned to waiting")
        self._set(label, state=JobState.waiting, runner=None, started=None)

    def toFront(self, label: str) -> None:
        """A waiting job, before every other on the board."""
        self._inState(label, JobState.waiting, "moved to the front")
        with Session(self.engine) as session:
            first = session.scalar(select(func.min(Job.place))) or 0
        self._set(label, place=first - 1)

    def remove(self, label: str) -> None:
        """A waiting job, off the board."""
        self._inState(label, JobState.waiting, "removed")
        with Session(self.engine) as session:
            session.delete(session.scalars(select(Job).where(Job.label == label)).one())
            session.commit()

    def clear(self) -> int:
        """Every job off the board, at once; how many. Their folders stay (an
        agent of one may be in a benchmark's pool). Refused while a job runs:
        its runner would record a job that is gone."""
        with Session(self.engine) as session, session.begin():
            running = session.scalars(select(Job.label).where(Job.state == JobState.running)).all()
            if running:
                raise ValueError(f"{', '.join(running)} running: cancel them, and clear once they have ended")
            cleared = len(session.scalars(select(Job.id)).all())
            session.execute(delete(Job))
        return cleared

    def spent(self) -> int:
        """The decisions every ended job trained."""
        with Session(self.engine) as session:
            return session.scalar(select(func.coalesce(func.sum(Job.decisions), 0))) or 0

    def _inState(self, label: str, state: JobState, act: str) -> Job:
        job = self.job(label)
        if job.state != state:
            raise ValueError(f"only a {state.value} job is {act}: {label} is {job.state.value}")
        return job

    def _set(self, label: str, **values) -> None:
        with Session(self.engine) as session:
            session.execute(update(Job).where(Job.label == label).values(**values))
            session.commit()
