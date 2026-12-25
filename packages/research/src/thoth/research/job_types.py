"""What each kind of job does, by its kind."""

from thoth.research.job_type import JobType
from thoth.research.league_job_type import LeagueJobType
from thoth.research.models import JobKind
from thoth.research.run_job_type import RunJobType

JOB_TYPES: dict[JobKind, JobType] = {JobKind.run: RunJobType(), JobKind.league: LeagueJobType()}
