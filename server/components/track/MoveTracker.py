import logging
from pymitter import EventEmitter
from events.JackEvent import JackHasNoValidMoves, JackMoved

from events.LevelEvent import MoveTrackSet


class MoveTracker:
    def __init__(self, ee: EventEmitter):
        super(MoveTracker, self).__init__()
        self.currentMoveIdx: int = -1
        self.maxMoves = 20
        self.ee = ee
        self.ee.on(MoveTrackSet.id, self.onMoveTrackSet)
        self.ee.on(JackMoved.id, self.onJackMoved)

    def onMoveTrackSet(self, ev: MoveTrackSet):
        logging.info(f"tracking move:{ev}")
        self.currentMoveIdx = ev.idx

    def onJackMoved(self, ev: JackMoved):
        logging.info(f"incrementing step..")
        self.currentMoveIdx += 1

        if self.currentMoveIdx >= self.maxMoves:
            self.ee.emit(JackHasNoValidMoves.id, JackHasNoValidMoves())
