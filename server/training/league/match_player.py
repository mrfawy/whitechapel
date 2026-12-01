from typing import Protocol

from rl.policies import Policy
from training.league.match_result import MatchResult


class MatchPlayer(Protocol):
    """What plays the league's evaluation matches: training.league.matches.play,
    or a stand-in in tests."""

    def __call__(self, jack: Policy, police: Policy, games: int, seed: int, /) -> MatchResult: ...
