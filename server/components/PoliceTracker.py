from pymitter import EventEmitter

from events.GameEvent import GameEvent
from events.JackEvent import JackPlaced
import logging

from events.PoliceEvent import PolicePlaced


class PoliceTracker:
    def __init__(self, ee: EventEmitter):
        super(PoliceTracker, self).__init__()
        self.ee = ee

        self.ee.on(PolicePlaced.id, self.onPolicePlaced)

    def onPolicePlaced(self, ev: PolicePlaced):
        logging.info(f"tracking police :{ev.actor} placed at:@{ev.at}")
