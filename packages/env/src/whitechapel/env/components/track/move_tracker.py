import logging

from pymitter import EventEmitter

from whitechapel.env.components.track.move_track import LAST_SQUARE
from whitechapel.env.events.jack_events import MoveAdvanced
from whitechapel.env.events.level_events import MoveTrackSet

log = logging.getLogger(__name__)


class MoveTracker:
    """Where Jack's pawn is on the move track (move_track.py)."""

    def __init__(self, events: EventEmitter):
        self.currentMove = 0
        events.on(MoveTrackSet.id, self.onMoveTrackSet)
        events.on(MoveAdvanced.id, self.onMoveAdvanced)

    def onMoveTrackSet(self, ev: MoveTrackSet):
        log.debug("move track starts at %d", ev.idx)
        self.currentMove = ev.idx

    def getMovesLeft(self) -> int:
        return LAST_SQUARE - self.currentMove

    def onMoveAdvanced(self, ev: MoveAdvanced):
        # Jack's pawn moves one space right (move_track.py). Once square 15 is used,
        # Jack is out of moves; whether that loses depends on him declaring escape,
        # so EscapeTheNight decides (rulebook p. 18, doc/rl-review.md G5, G6).
        self.currentMove += 1
        log.debug("move track: %d, %d moves left", self.currentMove, self.getMovesLeft())
