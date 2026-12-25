from dataclasses import dataclass

from thoth.core.side import Side


@dataclass(frozen=True)
class BenchmarkResult:
    """A played match of a side's benchmark (by its bot's name) against a player
    of the other side: its games, the benchmark's wins (a draw counting half) and the seed it
    started from."""

    side: Side
    name: str
    opponentId: int
    games: int
    wins: float
    seed: int
