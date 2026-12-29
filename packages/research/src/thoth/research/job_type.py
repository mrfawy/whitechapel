from pathlib import Path
from typing import Any, Protocol

from thoth.core.game import Game
from thoth.core.side import Side
from thoth.research.checked_job import CheckedJob
from thoth.research.job_recipe import JobRecipe
from thoth.research.models import Job
from thoth.research.study_setup import StudySetup


class JobType(Protocol):
    """What a kind of job does (models/job_kind.py names the kinds;
    job_types.py has one of these each): the file of the study's constraints
    laid over its config, the file of the game's example config of its kind
    (what a job's ideas are counted from), the key of its config that names
    it, the keys that say what it plays against rather than what its agent
    is, what the cost it declares counts (`costUnit`, after its decisions:
    nothing for a run's whole, " a generation" for a league's), its config
    read and checked, what it does (its recipe), its folder, running it, and
    once it is done, the decisions it trained, the agents it produced (each
    with its population), and its results in brief."""

    constraintsFile: str
    exampleFile: str
    labelKey: str
    matchKeys: tuple[str, ...]
    costUnit: str

    def parsed(self, game: Game, table: dict[str, Any]) -> object: ...

    def checked(self, setup: StudySetup, table: dict[str, Any]) -> CheckedJob: ...

    def recipe(self, setup: StudySetup, job: Job) -> JobRecipe: ...

    def folder(self, setup: StudySetup, label: str) -> Path: ...

    def execute(self, setup: StudySetup, job: Job) -> None: ...

    def decisions(self, setup: StudySetup, job: Job) -> int: ...

    def agents(self, setup: StudySetup, job: Job) -> list[tuple[Side, str]]: ...

    def brief(self, setup: StudySetup, job: Job) -> list[str]: ...
