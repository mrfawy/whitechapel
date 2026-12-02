from collections.abc import Iterator
from typing import Protocol

from training.league.match_job import MatchJob
from training.league.match_result import MatchResult


class MatchPlayer(Protocol):
    """What plays the league's evaluation matches, up to `workers` at a time,
    yielding each as it finishes (so the league records it at once):
    training.league.matches.playJobs, or a stand-in in tests."""

    def __call__(self, jobs: list[MatchJob], workers: int, /) -> Iterator[tuple[MatchJob, MatchResult]]: ...
