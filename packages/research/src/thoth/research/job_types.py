"""What each kind of job does, by its kind, and the constraints laid over it."""

from thoth.core.game import Game
from thoth.research.constraints import Constraints
from thoth.research.job_type import JobType
from thoth.research.league_job_type import LeagueJobType
from thoth.research.models import JobKind
from thoth.research.run_job_type import RunJobType
from thoth.train import paths

JOB_TYPES: dict[JobKind, JobType] = {JobKind.run: RunJobType(), JobKind.league: LeagueJobType()}


def constraintsOf(game: Game, kind: JobKind) -> Constraints:
    """The constraints of `game`'s study over its jobs of `kind`, as their file holds them now."""
    jobType = JOB_TYPES[kind]
    return Constraints.load(paths.STUDY_SETTINGS / game.name / jobType.constraintsFile, game, jobType.parsed)
