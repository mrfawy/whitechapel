from dataclasses import dataclass


@dataclass(frozen=True)
class MatchResult:
    """A played match to record: the player of the first seat against the one of
    the second, its games, the first seat's wins (a draw counting half), the
    games that met the game's own metric, and the seed it started from."""

    firstId: int
    secondId: int
    games: int
    firstWins: float
    metricHits: int
    seed: int
