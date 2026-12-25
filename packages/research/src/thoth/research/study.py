import json
from typing import Any

from sqlalchemy import create_engine

from thoth.core.game_registry import GAMES
from thoth.research import paths
from thoth.research.checked_job import CheckedJob
from thoth.research.constraints import Constraints
from thoth.research.git_commit import GitCommit
from thoth.research.job_queue import JobQueue
from thoth.research.job_types import JOB_TYPES
from thoth.research.models import Base, Job, JobKind
from thoth.research.named_jobs import namedLabels
from thoth.research.study_log import StudyLog
from thoth.research.study_setup import StudySetup
from thoth.train.benchmark.benchmark import Benchmark

DATABASE = "queue.sqlite"  # in a study's folder: its queue and its log
BUSY_SECONDS = 60  # how long a write waits for another process's to end


class Study:
    """One game's research: its setup (the game, its benchmark, its folder,
    its constraints) and its records, the board of its jobs and the log of its
    attempts, in one sqlite file (training/research/<game>/queue.sqlite). A
    context manager: `with Study.open(game) as study:` closes it at the end.

    A job is added as its config's table, read and checked first, under the
    constraints as they are then: its kind (a run or a league config), its
    label (new to the queue), the jobs it names (in the queue: it waits for
    them), the recipe it started from (`parent`, a job in the queue), and the
    commit it is added on. It starts under the constraints as they are when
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
        setup.constraints()  # a mistake in them: ValueError, before anything runs
        return cls(setup)

    def add(self, table: dict[str, Any], *, parent: str | None = None, change: str | None = None) -> Job:
        """The job the config's table describes, checked and added at the end of the board; the job."""
        game = table.get("game")
        if game != self.setup.game.name:
            raise ValueError(f"a job of {self.setup.game.name}'s study names its game, not {game!r}")
        kind = JobKind.of(table)
        _, checked = self.constrained(kind, table, self.setup.constraints())
        if self.queue.find(checked.label) is not None:
            raise ValueError(f"{checked.label} is a job of the queue already: a label names one job")
        if parent is not None:
            self.queue.job(parent)  # one the queue hasn't got: ValueError
        waits = namedLabels(table, (self.setup.runsFolder, self.setup.leaguesFolder))
        for label in waits:
            self.queue.job(label)
        commit = GitCommit.current()
        job = Job(
            label=checked.label,
            kind=kind,
            config=json.dumps(table),
            waitsFor=json.dumps(waits),
            parent=parent,
            change=change,
            commit=commit.commit,
            dirty=commit.dirty,
            cost=checked.cost,
        )
        return self.queue.add(job)

    def start(self, job: Job) -> Job:
        """A claimed job's config under the constraints as they are now,
        recorded with their fingerprint and its cost: the config it runs with
        (one they make wrong: ValueError)."""
        constraints = self.setup.constraints()
        table, checked = self.constrained(job.kind, job.table, constraints)
        self.queue.started(job.label, table, constraints.fingerprint, checked.cost)
        return self.queue.job(job.label)

    def constrained(
        self, kind: JobKind, table: dict[str, Any], constraints: Constraints
    ) -> tuple[dict[str, Any], CheckedJob]:
        """A job's config under `constraints`, and that config checked."""
        jobType = JOB_TYPES[kind]
        constrained = jobType.constrained(constraints, table)
        return constrained, jobType.checked(self.setup, constrained)

    def close(self) -> None:
        self.engine.dispose()

    def __enter__(self) -> "Study":
        return self

    def __exit__(self, *exception) -> None:
        self.close()
