from whitechapel.env.components.track.move_tracker import MoveTracker
from whitechapel.env.components.track.police_tracker import PoliceTracker


class GameMoveContext:
    """What a Jack move is judged against in a game (a MoveContext), from the
    trackers that follow it: the officers' crossings and the moves left."""

    def __init__(self, police: PoliceTracker, moves: MoveTracker):
        self._police = police
        self._moves = moves

    def policeCrossings(self) -> frozenset[str]:
        return frozenset(loc.id for loc in self._police.getAllPoliceLocations())

    def movesLeftAfterMove(self) -> int:
        return self._moves.getMovesLeft() - 1
