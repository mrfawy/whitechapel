import logging

from pymitter import EventEmitter

from components.track.move_track import LAST_SQUARE
from events.jack_events import MoveAdvanced
from events.level_events import MoveTrackSet


class MoveTracker:
    def __init__(self, ee: EventEmitter):
        super().__init__()
        self.startMove: int = 0
        self.currentMove: int = self.startMove
        self.ee = ee
        self.ee.on(MoveTrackSet.id, self.onMoveTrackSet)
        self.ee.on(MoveAdvanced.id, self.onMoveAdvanced)

    def onMoveTrackSet(self, ev: MoveTrackSet):
        logging.info(f"tracking move:{ev}")
        self.startMove = ev.idx
        self.currentMove = ev.idx

    def getMovesLeft(self):
        return LAST_SQUARE - self.currentMove

    def onMoveAdvanced(self, ev: MoveAdvanced):
        # Jack's pawn moves one space right (move_track.py). Once square 15 is used,
        # Jack is out of moves; whether that loses depends on him declaring escape,
        # so EscapeTheNight decides (rulebook p. 18, doc/rl-review.md G5, G6).
        self.currentMove += 1
        logging.info(f"Move:{self.currentMove}")
