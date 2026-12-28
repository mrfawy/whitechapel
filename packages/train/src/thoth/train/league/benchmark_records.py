from sqlalchemy import select

from thoth.core.side import Side
from thoth.train.league.benchmark_result import BenchmarkResult
from thoth.train.league.models import BenchmarkMatch
from thoth.train.league.record_set import RecordSet


class BenchmarkRecords(RecordSet):
    """The matches of each side's benchmark (its config's) against the other side's players."""

    def add(self, result: BenchmarkResult) -> None:
        match = BenchmarkMatch(
            side=result.side.value,
            name=result.name,
            opponentId=result.opponentId,
            games=result.games,
            wins=result.wins,
            seed=result.seed,
        )
        self.session.add(match)
        self._commit()

    def latest(self, side: Side) -> str | None:
        """The side's benchmark that played last (the config's now, once it has
        played); None if none has."""
        query = select(BenchmarkMatch.name).where(BenchmarkMatch.side == side.value)
        return self.session.scalar(query.order_by(BenchmarkMatch.id.desc()).limit(1))

    def all(self) -> list[BenchmarkMatch]:
        """Every benchmark's matches, oldest first."""
        return list(self.session.scalars(select(BenchmarkMatch).order_by(BenchmarkMatch.id)))

    def of(self, side: Side, name: str) -> list[BenchmarkMatch]:
        """The matches of the side's benchmark `name`, oldest first."""
        query = select(BenchmarkMatch).where(BenchmarkMatch.side == side.value, BenchmarkMatch.name == name)
        return list(self.session.scalars(query.order_by(BenchmarkMatch.id)))
