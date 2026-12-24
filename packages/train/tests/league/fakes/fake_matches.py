from collections.abc import Callable, Iterator

from whitechapel.core.episode_end import EpisodeEnd
from whitechapel.core.game import Game
from whitechapel.toy.toy_game import CATCH
from whitechapel.train.matches.match_job import MatchJob
from whitechapel.train.matches.played_match import PlayedMatch
from whitechapel.train.tally import Tally


class FakeMatches:
    """Stands in for train.matches.matches.playJobs: the first side's (the
    runner's) share of the games is scripted from the two players' specs,
    `score(runnerSpec, chaserSpec)`, and the matches are played one by one, in
    order; the games the runner loses are catches. No game is played, so
    none is traced.

    `failAt(runnerSpec, chaserSpec, played)` (optional) says when to crash, with
    `played` the number of matches played so far. `calls` lists the pairs played."""

    def __init__(self, score: Callable[[str, str], float], failAt: Callable[[str, str, int], bool] | None = None):
        self.score = score
        self.failAt = failAt
        self.calls: list[tuple[str, str]] = []

    def __call__(self, game: Game, jobs: list[MatchJob], workers: int) -> Iterator[tuple[MatchJob, PlayedMatch]]:
        first, second = game.sides
        for job in jobs:
            if self.failAt is not None and self.failAt(job.firstSpec, job.secondSpec, len(self.calls)):
                raise RuntimeError("match crashed")
            self.calls.append((job.firstSpec, job.secondSpec))
            wins = round(job.games * self.score(job.firstSpec, job.secondSpec))
            tally = Tally()
            for g in range(job.games):
                tally.add(EpisodeEnd(first) if g < wins else EpisodeEnd(second, frozenset({CATCH})))
            yield job, PlayedMatch(tally)
