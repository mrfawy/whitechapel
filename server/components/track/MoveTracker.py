import logging
from pymitter import EventEmitter
from events.JackEvent import JackHasNoValidMoves, JackMoved, MoveAdvanced

from events.LevelEvent import MoveTrackSet


class MoveTracker:
    def __init__(self, ee: EventEmitter):
        super(MoveTracker, self).__init__()
        self.startMove: int = 0
        self.currentMove: int = self.startMove
        self.maxMoves = 19
        self.ee = ee
        self.ee.on(MoveTrackSet.id, self.onMoveTrackSet)
        self.ee.on(MoveAdvanced.id, self.onMoveAdvanced)

    def isLastMove(self):
        return self.currentMove == self.maxMoves

    def onMoveTrackSet(self, ev: MoveTrackSet):
        logging.info(f"tracking move:{ev}")
        self.startMove = ev.idx
        self.currentMove = ev.idx

    def getMovesLeft(self):
        return self.maxMoves - self.currentMove

    def onMoveAdvanced(self, ev: MoveAdvanced):
        if self.isLastMove():
            self.ee.emit(JackHasNoValidMoves.id, JackHasNoValidMoves())

        else:
            self.currentMove += 1

        logging.info(f"Move:{self.currentMove}")
