from pymitter import EventEmitter

from events.GameEvent import GameEvent
from events.JackEvent import JackPlaced
import logging


class JackTracker:
    def __init__(self, ee: EventEmitter):
        super(JackTracker, self).__init__()
        self.ee = ee

        self.ee.on(JackPlaced.id, self.onJackPlaced)

    def onJackPlaced(self, ev: JackPlaced):
        logging.info(f"tracking jack placed at:{ev.at}")
