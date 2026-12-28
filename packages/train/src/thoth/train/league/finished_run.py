from dataclasses import dataclass

from thoth.train.league.run_match_result import RunMatchResult


@dataclass(frozen=True)
class FinishedRun:
    """What a finished training run leaves on record: its name, its last
    checkpoint, its last evaluation's win rate and a random learner's, and
    that evaluation's games against each opponent from each seat."""

    run: str
    path: str
    lastRate: float
    randomRate: float
    matches: tuple[RunMatchResult, ...] = ()
