from pathlib import Path
from typing import Any, Protocol

from thoth.core.side import Side
from thoth.research.checked_job import CheckedJob
from thoth.research.constraints import Constraints
from thoth.research.models import Job
from thoth.research.study_setup import StudySetup
from thoth.train.benchmark.benchmark_ruler import BenchmarkRuler


class JobType(Protocol):
    """What a kind of job does (models/job_kind.py names the kinds;
    job_types.py has one of these each): its config as it runs under the
    study's constraints, read and checked, its folder, running it, and once it
    is done, the decisions it trained, the agents it produced (each with its
    population, for the keep rule), what follows once they are judged, and its
    results in brief."""

    def constrained(self, constraints: Constraints, table: dict[str, Any]) -> dict[str, Any]: ...

    def checked(self, setup: StudySetup, table: dict[str, Any]) -> CheckedJob: ...

    def folder(self, setup: StudySetup, label: str) -> Path: ...

    def execute(self, setup: StudySetup, job: Job) -> None: ...

    def decisions(self, setup: StudySetup, job: Job) -> int: ...

    def agents(self, setup: StudySetup, job: Job) -> list[tuple[Side, str]]: ...

    def afterJudged(self, setup: StudySetup, job: Job, ruler: BenchmarkRuler) -> None: ...

    def brief(self, setup: StudySetup, job: Job) -> list[str]: ...
