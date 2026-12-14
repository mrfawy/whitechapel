from dataclasses import dataclass

from whitechapel.env.components.track.move_track import LAST_SQUARE


@dataclass
class FakeMoveContext:
    """What a test's Jack moves are judged against (a MoveContext): officers on
    these crossings, and a whole night's moves left by default."""

    crossings: frozenset[str] = frozenset()
    movesLeft: int = LAST_SQUARE - 1

    def policeCrossings(self) -> frozenset[str]:
        return self.crossings

    def movesLeftAfterMove(self) -> int:
        return self.movesLeft
