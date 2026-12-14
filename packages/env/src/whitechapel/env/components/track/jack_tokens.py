from dataclasses import dataclass

from whitechapel.env.components.track.move_track import COACH_LEGS


@dataclass(frozen=True)
class JackTokens:
    """Jack's special-move tokens left tonight, and his moves left: what decides
    which special moves he may make (rulebook pp. 19-20). Public: the police see
    each token as it's used."""

    coach: int
    alley: int
    movesLeft: int

    @property
    def canTakeCoach(self) -> bool:
        """A coach token, and moves left for both its legs."""
        return self.coach > 0 and self.movesLeft >= COACH_LEGS

    @property
    def canTakeAlley(self) -> bool:
        return self.alley > 0
