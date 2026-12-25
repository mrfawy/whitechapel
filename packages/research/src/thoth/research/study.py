import json
from typing import Any

from sqlalchemy import create_engine

from thoth.core.game_registry import GAMES
from thoth.research import paths
from thoth.research.git_commit import GitCommit
from thoth.research.harness import Harness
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
    """One game's research: its setup (the game, its harness, its benchmark
    version, its folder) and its records, the queue of its jobs and the log of
    its attempts, in one sqlite file (training/research/<game>/queue.sqlite).
    A context manager: `with Study.open(game) as study:` closes it at the end.

    A job is added as its config's table, read and checked first: its kind
    (a run or a league config), its label (new to the queue), a run's length
    (the harness's), the jobs it names (in the queue: it waits for them), the
    recipe it started from (`parent`, a job in the queue), and the commit it
    is added on."""

    def __init__(self, setup: StudySetup):
        self.setup = setup
        setup.folder.mkdir(parents=True, exist_ok=True)
        self.engine = create_engine(f"sqlite:///{setup.folder / DATABASE}", connect_args={"timeout": BUSY_SECONDS})
        Base.metadata.create_all(self.engine)
        self.queue = JobQueue(self.engine)
        self.log = StudyLog(self.engine)

    @classmethod
    def open(cls, game: str) -> "Study":
        """The study of the game registered as `game`, from its harness."""
        harness = Harness.forGame(game)
        loaded = GAMES.load(game)
        return cls(StudySetup(loaded, harness, Benchmark.load(loaded, harness.benchmark), paths.STUDIES / game))

    def add(self, table: dict[str, Any], *, priority: int = 0, parent: str | None = None, change: str | None = None):
        """The job the config's table describes, checked and added; the job."""
        game = table.get("game")
        if game != self.setup.game.name:
            raise ValueError(f"a job of {self.setup.game.name}'s study names its game, not {game!r}")
        kind = JobKind.of(table)
        checked = JOB_TYPES[kind].checked(self.setup, table)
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
            priority=priority,
            waitsFor=json.dumps(waits),
            parent=parent,
            change=change,
            commit=commit.commit,
            dirty=commit.dirty,
            cost=checked.cost,
        )
        return self.queue.add(job)

    def close(self) -> None:
        self.engine.dispose()

    def __enter__(self) -> "Study":
        return self

    def __exit__(self, *exception) -> None:
        self.close()
