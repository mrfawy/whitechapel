from typing import Dict
from pymitter import EventEmitter

import logging
from components.graph.PoliceGraph import PoliceGraph, PoliceLocation
from events.GameEvent import ActorType

from events.PoliceEvent import PolicePlaced


class PoliceTracker:
    def __init__(self, ee: EventEmitter):
        super(PoliceTracker, self).__init__()
        self.ee = ee
        self.reset()
        self.ee.on(PolicePlaced.id, self.onPolicePlaced)

    def reset(self):
        self.policeLoc: Dict[ActorType, PoliceLocation] = {}

    def onPolicePlaced(self, ev: PolicePlaced):
        logging.info(f"tracking police :{ev.actor} placed at:@{ev.at}")
        self.policeLoc[ev.actor.actorType] = ev.at
