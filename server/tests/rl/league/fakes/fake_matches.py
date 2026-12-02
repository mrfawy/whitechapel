from collections.abc import Callable, Iterator

from training.league.match_job import MatchJob
from training.league.match_result import MatchResult


class FakeMatches:
    """Stands in for training.league.matches.playJobs: Jack's share of the games
    is scripted from the two players' specs, `score(jackSpec, policeSpec)`, and
    the matches are played one by one, in order.

    `failAt(jackSpec, policeSpec, played)` (optional) says when to crash, with
    `played` the number of matches played so far. `calls` lists the pairs played."""

    def __init__(self, score: Callable[[str, str], float], failAt: Callable[[str, str, int], bool] | None = None):
        self.score = score
        self.failAt = failAt
        self.calls: list[tuple[str, str]] = []

    def __call__(self, jobs: list[MatchJob], workers: int) -> Iterator[tuple[MatchJob, MatchResult]]:
        for job in jobs:
            if self.failAt is not None and self.failAt(job.jackSpec, job.policeSpec, len(self.calls)):
                raise RuntimeError("match crashed")
            self.calls.append((job.jackSpec, job.policeSpec))
            wins = round(job.games * self.score(job.jackSpec, job.policeSpec))
            yield job, MatchResult(job.games, wins, job.games - wins)
