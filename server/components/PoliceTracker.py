from pymitter import EventEmitter

import logging

from events.PoliceEvent import PolicePlaced


class PoliceTracker:
    def __init__(self, ee: EventEmitter):
        super(PoliceTracker, self).__init__()
        self.ee = ee
        self.reset()
        self.ee.on(PolicePlaced.id, self.onPolicePlaced)

    def reset(self):
        self.policeLoc = {}

    def onPolicePlaced(self, ev: PolicePlaced):
        logging.info(f"tracking police :{ev.actor} placed at:@{ev.at}")
        self.policeLoc[ev.actor.actorType] = ev.at
