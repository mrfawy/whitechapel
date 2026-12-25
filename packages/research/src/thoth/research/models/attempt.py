from datetime import datetime

from sqlalchemy import ForeignKey
from sqlalchemy.orm import Mapped, mapped_column, relationship

from thoth.research.models.base import Base
from thoth.research.models.job import Job
from thoth.train.estimate import Estimate


class Attempt(Base):
    """One row of a study's log: an agent a finished job produced (a run's
    last.pt, a league's pick of a population), measured on the benchmark's
    active pool (`pool`: the benchmark log's record it came from, 0 for the
    anchors alone) and judged by the keep rule against its population's kept
    best (`best`, None for the population's first) measured on the same pool:
    its score and the difference with their variances (the noise), and
    whether it was kept. The job holds the recipe it started from, what it
    changed, its commit and its decisions."""

    __tablename__ = "attempts"

    id: Mapped[int] = mapped_column(primary_key=True)
    jobId: Mapped[int] = mapped_column(ForeignKey("jobs.id"))
    job: Mapped[Job] = relationship(lazy="joined")
    population: Mapped[str]  # its population's side value (a symmetric game's first seat)
    agent: Mapped[str]
    pool: Mapped[int]
    score: Mapped[float]
    scoreVariance: Mapped[float]
    best: Mapped[str | None]  # the kept best it was compared with
    difference: Mapped[float | None]
    differenceVariance: Mapped[float | None]
    kept: Mapped[bool]
    added: Mapped[datetime] = mapped_column(default=datetime.now)

    @property
    def scoreEstimate(self) -> Estimate:
        return Estimate(self.score, self.scoreVariance)

    @property
    def differenceEstimate(self) -> Estimate | None:
        if self.difference is None or self.differenceVariance is None:
            return None
        return Estimate(self.difference, self.differenceVariance)
