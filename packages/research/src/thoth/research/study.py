import json
from typing import Any

from sqlalchemy import create_engine, delete, select
from sqlalchemy.orm import Session

from thoth.core.game_registry import GAMES
from thoth.research import paths
from thoth.research.checked_job import CheckedJob
from thoth.research.git_commit import GitCommit
from thoth.research.job_queue import JobQueue
from thoth.research.job_types import JOB_TYPES, constraintsOf
from thoth.research.models import Attempt, Base, Job, JobKind, JobState
from thoth.research.named_jobs import namedLabels
from thoth.research.study_log import StudyLog
from thoth.research.study_setup import StudySetup
from thoth.train.benchmark.benchmark import Benchmark

DATABASE = "queue.sqlite"  # in a study's folder: its queue and its log
BUSY_SECONDS = 60  # how long a write waits for another process's to end


class Study:
    """One game's research: its setup (the game, its benchmark, its folder)
    and its records, the board of its jobs and the log of its
    attempts, in one sqlite file (training/research/<game>/queue.sqlite). A
    context manager: `with Study.open(game) as study:` closes it at the end.

    A job is added as its config's table, read and checked first, under the
    constraints of its kind (job_types.py) as they are then: its kind (a run or a league config), its
    label (new to the queue), the jobs it names (in the queue: it waits for
    them), and the commit it is added on; its folder, which its label names,
    must not be there yet (an earlier job's, left by `clear`). It starts under the constraints as they are when
    it starts."""

    def __init__(self, setup: StudySetup):
        self.setup = setup
        setup.folder.mkdir(parents=True, exist_ok=True)
        self.engine = create_engine(f"sqlite:///{setup.folder / DATABASE}", connect_args={"timeout": BUSY_SECONDS})
        Base.metadata.create_all(self.engine)
        self.queue = JobQueue(self.engine)
        self.log = StudyLog(self.engine)

    @classmethod
    def open(cls, game: str) -> "Study":
        """The study of the game registered as `game`: its constraints checked, its benchmark loaded."""
        loaded = GAMES.load(game)
        setup = StudySetup(loaded, Benchmark.load(loaded), paths.STUDIES / game)
        for kind in JobKind:
            constraintsOf(loaded, kind)  # a mistake in them: ValueError, before anything runs
        return cls(setup)

    def add(self, table: dict[str, Any], *, description: str | None = None) -> Job:
        """The job the config's table describes, checked and added at the end of the board; the job."""
        game = table.get("game")
        if game != self.setup.game.name:
            raise ValueError(f"a job of {self.setup.game.name}'s study names its game, not {game!r}")
        kind = JobKind.of(table)
        _, checked = self.constrained(kind, table)
        if self.queue.find(checked.label) is not None:
            raise ValueError(f"{checked.label} is a job of the queue already: a label names one job")
        folder = JOB_TYPES[kind].folder(self.setup, checked.label)
        if folder.exists():
            raise ValueError(f"{checked.label}: its folder {folder} is an earlier job's: another label, or delete it")
        waits = namedLabels(table, (self.setup.runsFolder, self.setup.leaguesFolder))
        for label in waits:
            self.queue.job(label)
        commit = GitCommit.current()
        job = Job(
            label=checked.label,
            kind=kind,
            config=json.dumps(table),
            waitsFor=json.dumps(waits),
            description=description,
            commit=commit.commit,
            dirty=commit.dirty,
            cost=checked.cost,
        )
        return self.queue.add(job)

    def start(self, job: Job) -> Job:
        """A claimed job's config under the constraints as they are now,
        recorded with its cost: the config it runs with (one they make
        wrong: ValueError)."""
        table, checked = self.constrained(job.kind, job.table)
        self.queue.started(job.label, table, checked.cost)
        return self.queue.job(job.label)

    def constrained(self, kind: JobKind, table: dict[str, Any]) -> tuple[dict[str, Any], CheckedJob]:
        """A job's config under the constraints of its kind as they are now, and that config checked."""
        constrained = constraintsOf(self.setup.game, kind).overlaid(table)
        return constrained, JOB_TYPES[kind].checked(self.setup, constrained)

    def clear(self) -> tuple[int, int]:
        """Every job off the board and every attempt out of the log, at once;
        how many of each. Their folders stay (a promotion may have put an
        agent of one in the benchmark's pool). Refused while a job runs: its
        runner would record a job that is gone."""
        with Session(self.engine) as session, session.begin():
            running = session.scalars(select(Job.label).where(Job.state == JobState.running)).all()
            if running:
                raise ValueError(f"{', '.join(running)} running: cancel them, and clear once they have ended")
            attempts = len(session.scalars(select(Attempt.id)).all())
            jobs = len(session.scalars(select(Job.id)).all())
            session.execute(delete(Attempt))
            session.execute(delete(Job))
        return jobs, attempts

    def close(self) -> None:
        self.engine.dispose()

    def __enter__(self) -> "Study":
        return self

    def __exit__(self, *exception) -> None:
        self.close()
