import tomllib
from dataclasses import dataclass
from typing import Any

from thoth.research.config_changes import DEFAULT, flattened
from thoth.research.job_types import JOB_TYPES, constraintsOf
from thoth.research.models import JobKind
from thoth.research.study_setup import StudySetup
from thoth.train import paths

Changes = dict[str, str]  # each changed key's path and its value in words


@dataclass(frozen=True)
class JobExample:
    """A kind of job's example config in a study (research/<game>/: its
    exampleFile; none: empty), and the keys a job's changes from it leave out:
    those the study's constraints fix, the job's name, its game and what it
    plays against."""

    table: dict[str, Any]
    flat: dict[str, Any]  # its values by their keys' paths
    ignored: frozenset[str]

    @classmethod
    def of(cls, setup: StudySetup, kind: JobKind) -> "JobExample":
        jobType = JOB_TYPES[kind]
        path = paths.STUDY_SETTINGS / setup.game.name / jobType.exampleFile
        table = tomllib.loads(path.read_text()) if path.exists() else {}
        fixed = flattened(constraintsOf(setup.game, kind).overlaid({}, 0))
        return cls(table, flattened(table), frozenset({*fixed, *jobType.matchKeys, jobType.labelKey, "game"}))

    def isIdea(self, key: str, value: object) -> bool:
        """Whether a job's changed value is one of its own ideas: not a key
        left to its default, nor a value the example has (as a PPO run after
        an imitation sets its PPO keys back)."""
        return value != DEFAULT and self.flat.get(key) != value
