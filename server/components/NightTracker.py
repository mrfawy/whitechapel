from pymitter import EventEmitter
from Game import GameEvent
import logging


class NightTracker:
    def __init__(self, ee: EventEmitter):
        super(NightTracker, self).__init__()
        self.currentNight = None
        self.maxNights = 4
        self.ee = ee
        self.ee.on(GameEvent.start, self.onGameStart)

    def onGameStart(self, args):
        self.currentNight = 1
        logging.info(f"{self.currentNight}")
