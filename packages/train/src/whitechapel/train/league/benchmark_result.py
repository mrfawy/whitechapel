from dataclasses import dataclass

from whitechapel.core.population import Population


@dataclass(frozen=True)
class BenchmarkResult:
    """A played match of a population's benchmark (by its bot's name) against a
    player of its opponents: its games, the benchmark's wins (a draw counting
    half), the seed it started from, and whether the benchmark took the first seat."""

    population: Population
    name: str
    opponentId: int
    games: int
    wins: float
    seed: int
    benchmarkFirst: bool
