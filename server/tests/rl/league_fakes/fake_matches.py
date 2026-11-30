from typing import Callable, List, Optional, Tuple

from training.league.match_result import MatchResult
from tests.rl.league_fakes.specs import specOf


class FakeMatches:
    """Stands in for training.league.matches.play: Jack's share of the games is
    scripted from the two players' specs, `score(jackSpec, policeSpec)`.

    `failAt(jackSpec, policeSpec, played)` (optional) says when to crash, with
    `played` the number of matches played so far. `calls` lists the pairs played."""

    def __init__(self, score: Callable[[str, str], float],
                 failAt: Optional[Callable[[str, str, int], bool]] = None):
        self.score = score
        self.failAt = failAt
        self.calls: List[Tuple[str, str]] = []

    def __call__(self, jack, police, games: int, seed: int) -> MatchResult:
        jackSpec, policeSpec = specOf(jack), specOf(police)
        if self.failAt is not None and self.failAt(jackSpec, policeSpec, len(self.calls)):
            raise RuntimeError("match crashed")
        self.calls.append((jackSpec, policeSpec))
        wins = round(games * self.score(jackSpec, policeSpec))
        return MatchResult(games, wins, games - wins)
