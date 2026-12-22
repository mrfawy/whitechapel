from sqlalchemy import select

from whitechapel.core.population import Population
from whitechapel.train.league.benchmark_result import BenchmarkResult
from whitechapel.train.league.models import BenchmarkMatch
from whitechapel.train.league.record_set import RecordSet


class BenchmarkRecords(RecordSet):
    """The matches of each population's benchmark (its config's) against its opponents' players."""

    def add(self, result: BenchmarkResult) -> None:
        match = BenchmarkMatch(
            population=result.population.name,
            name=result.name,
            opponentId=result.opponentId,
            games=result.games,
            wins=result.wins,
            seed=result.seed,
            benchmarkFirst=result.benchmarkFirst,
        )
        self.session.add(match)
        self._commit()

    def latest(self, population: Population) -> str | None:
        """The population's benchmark that played last (the config's now, once it
        has played); None if none has."""
        query = select(BenchmarkMatch.name).where(BenchmarkMatch.population == population.name)
        return self.session.scalar(query.order_by(BenchmarkMatch.id.desc()).limit(1))

    def of(self, population: Population, name: str) -> list[BenchmarkMatch]:
        """The matches of the population's benchmark `name`, oldest first."""
        query = select(BenchmarkMatch).where(BenchmarkMatch.population == population.name, BenchmarkMatch.name == name)
        return list(self.session.scalars(query.order_by(BenchmarkMatch.id)))
