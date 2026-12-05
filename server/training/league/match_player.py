from collections.abc import Iterator
from typing import Protocol

from core.game import Game
from training.league.match_job import MatchJob
from training.tally import Tally


class MatchPlayer(Protocol):
    """What plays the league's evaluation matches of `game`, up to `workers` at
    a time, yielding each as it finishes (so the league records it at once):
    training.league.matches.playJobs, or a stand-in in tests."""

    def __call__(self, game: Game, jobs: list[MatchJob], workers: int, /) -> Iterator[tuple[MatchJob, Tally]]: ...
