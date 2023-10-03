from pymitter import EventEmitter
import logging

from events.GameEvent import GameStarted


class NightTracker:
    def __init__(self, ee: EventEmitter):
        super(NightTracker, self).__init__()
        self.currentNight = None
        self.maxNights = 4
        self.ee = ee
        self.ee.on(GameStarted.id, self.onGameStart)

    def onGameStart(self, args):
        self.currentNight = 1
        logging.info(f"{self.currentNight}")
