import logging
from pymitter import EventEmitter

from events.LevelEvent import MoveTrackSet


class MoveTracker:
    def __init__(self, ee: EventEmitter):
        super(MoveTracker, self).__init__()
        self.currentNightIdx = None
        self.maxNights = 20
        self.ee = ee
        self.ee.on(MoveTrackSet.id, self.onMoveTrackSet)

    def onMoveTrackSet(self, ev: MoveTrackSet):
        logging.info(f"tracking night:{ev}")
        self.currentNightIdx = ev.idx

    def getSpace(self):
        return [1, 2, 3, 4]
