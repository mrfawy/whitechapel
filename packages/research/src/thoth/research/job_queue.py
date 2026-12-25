from datetime import datetime
from typing import cast

from sqlalchemy import CursorResult, Engine, func, select, update
from sqlalchemy.orm import Session

from thoth.research.models import Job, JobState


class JobQueue:
    """A study's jobs and their states, in its sqlite file: each call one
    session and one transaction, so several runners and the `queue` command
    share the file, each seeing what the others wrote. A runner takes the
    highest priority first, then the oldest, of the waiting jobs whose named
    jobs are done; its claim is one conditional update, so two runners never
    take the same job."""

    def __init__(self, engine: Engine):
        self.engine = engine

    def add(self, job: Job) -> Job:
        with Session(self.engine, expire_on_commit=False) as session:
            session.add(job)
            session.commit()
        return job

    def jobs(self) -> list[Job]:
        """Every job, in the order they were added."""
        with Session(self.engine) as session:
            return list(session.scalars(select(Job).order_by(Job.id)))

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
            waiting = select(Job).where(Job.state == JobState.waiting).order_by(Job.priority.desc(), Job.id)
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

    def finish(self, label: str, decisions: int) -> None:
        self._set(label, state=JobState.done, decisions=decisions, finished=datetime.now())

    def fail(self, label: str, error: str) -> None:
        self._set(label, state=JobState.failed, error=error, finished=datetime.now())

    def release(self, label: str) -> None:
        """A running job whose runner died, waiting again."""
        self._inState(label, JobState.running, "released")
        self._set(label, state=JobState.waiting, runner=None, started=None)

    def reprioritised(self, label: str, change: int) -> int:
        """A waiting job's priority changed by `change`; its new priority."""
        job = self._inState(label, JobState.waiting, "promoted or demoted")
        self._set(label, priority=job.priority + change)
        return job.priority + change

    def remove(self, label: str) -> None:
        """A waiting job, out of the queue."""
        self._inState(label, JobState.waiting, "removed")
        with Session(self.engine) as session:
            session.delete(session.scalars(select(Job).where(Job.label == label)).one())
            session.commit()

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
