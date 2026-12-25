from dataclasses import dataclass


@dataclass(frozen=True)
class MatchResult:
    """A played match to record: a first-side player against a second-side one,
    its games, the first side's wins (a draw counting half), the games that met
    the game's own metric, and the seed it started from."""

    firstId: int
    secondId: int
    games: int
    firstWins: float
    metricHits: int
    seed: int
