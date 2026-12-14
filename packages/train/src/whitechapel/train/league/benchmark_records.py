from sqlalchemy import select

from whitechapel.core.side import Side
from whitechapel.train.league.benchmark_result import BenchmarkResult
from whitechapel.train.league.models import BenchmarkMatch
from whitechapel.train.league.record_set import RecordSet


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

    def of(self, side: Side, name: str) -> list[BenchmarkMatch]:
        """The matches of the side's benchmark `name`, oldest first."""
        query = select(BenchmarkMatch).where(BenchmarkMatch.side == side.value, BenchmarkMatch.name == name)
        return list(self.session.scalars(query.order_by(BenchmarkMatch.id)))
