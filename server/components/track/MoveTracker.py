import logging
from pymitter import EventEmitter
from events.JackEvent import JackHasNoValidMoves, JackMoved, MoveAdvanced

from events.LevelEvent import MoveTrackSet


class MoveTracker:
    def __init__(self, ee: EventEmitter):
        super(MoveTracker, self).__init__()
        self.startMove: int = 0
        self.currentMove: int = self.startMove
        self.maxMoves = 19  # index of square 15, the last space on the move track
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
        # Jack's pawn moves one space right. The track is V IV III II I | 1 ... 15
        # (indices 0..19); landing on square 15 without reaching the hideout means
        # Jack is out of moves and loses (rulebook p. 18, doc/rl-review.md G5).
        self.currentMove += 1
        logging.info(f"Move:{self.currentMove}")
        if self.currentMove >= self.maxMoves:
            self.ee.emit(JackHasNoValidMoves.id, JackHasNoValidMoves())
