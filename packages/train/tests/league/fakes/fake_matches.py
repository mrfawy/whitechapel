import math
from collections.abc import Callable, Iterator

from thoth.core.episode_end import EpisodeEnd
from thoth.core.game import Game
from thoth.train.matches.match_job import MatchJob
from thoth.train.matches.played_match import PlayedMatch
from thoth.train.tally import Tally
from toychase.toy_game import CATCH


class FakeMatches:
    """Stands in for train.matches.matches.playJobs: the first side's (the
    runner's) share of the games is scripted from the two players' specs,
    `score(runnerSpec, chaserSpec)`, and the matches are played one by one, in
    order; the games the runner loses are catches. No game is played, so
    none is traced.

    As a real game's, a game's result depends only on its players and its
    seed: of consecutive seeds, the runner wins a `score` share spread evenly
    (game s is a win when floor((s + 1)·score) passes floor(s·score)), so a
    run of games has the same record however it is split into matches.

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
            score = self.score(job.firstSpec, job.secondSpec)
            tally = Tally()
            for seed in range(job.seed, job.seed + job.games):
                won = math.floor((seed + 1) * score) > math.floor(seed * score)
                tally.add(EpisodeEnd(first) if won else EpisodeEnd(second, frozenset({CATCH})))
            yield job, PlayedMatch(tally)
