from sqlalchemy import Engine, select
from sqlalchemy.orm import Session

from thoth.research.models import Attempt


class StudyLog:
    """The study's log, in its sqlite file: every attempt the keep rule
    judged, in order. A population's kept attempts are its line of progress,
    the last of them its kept best."""

    def __init__(self, engine: Engine):
        self.engine = engine

    def add(self, attempt: Attempt) -> Attempt:
        with Session(self.engine, expire_on_commit=False) as session:
            session.add(attempt)
            session.commit()
            session.refresh(attempt, ["job"])
        return attempt

    def attempts(self, population: str | None = None) -> list[Attempt]:
        """Every attempt (of `population`, when given), in order."""
        query = select(Attempt).order_by(Attempt.id)
        if population is not None:
            query = query.where(Attempt.population == population)
        with Session(self.engine) as session:
            return list(session.scalars(query))

    def kept(self, population: str) -> list[Attempt]:
        """The population's kept attempts, in order: the last is its kept best."""
        return [attempt for attempt in self.attempts(population) if attempt.kept]

    def keptBest(self, population: str) -> Attempt | None:
        kept = self.kept(population)
        return kept[-1] if kept else None
