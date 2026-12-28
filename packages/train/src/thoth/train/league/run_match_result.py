from dataclasses import dataclass


@dataclass(frozen=True)
class RunMatchResult:
    """A run's last evaluation games against one of its opponents from one
    seat, to record with the run (models/run_match.py): the opponent, whether
    the learner played the game's first side, the games, the first side's
    wins (a draw counting half), the games that met the game's own metric, and
    the first game's seed."""

    opponentId: int
    learnerFirst: bool
    games: int
    firstWins: float
    metricHits: int
    seed: int
