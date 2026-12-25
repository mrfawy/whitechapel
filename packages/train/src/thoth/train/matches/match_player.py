from collections.abc import Iterator
from typing import Protocol

from thoth.core.game import Game
from thoth.train.matches.match_job import MatchJob
from thoth.train.matches.played_match import PlayedMatch


class MatchPlayer(Protocol):
    """What plays evaluation matches of `game` (the league's, a training run's
    evaluations), up to `workers` at a time, yielding each as it finishes (so
    the league records it at once): train.matches.matches.playJobs, or a
    stand-in in tests."""

    def __call__(self, game: Game, jobs: list[MatchJob], workers: int, /) -> Iterator[tuple[MatchJob, PlayedMatch]]: ...
