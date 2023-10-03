from pymitter import EventEmitter
import logging


class NightTracker:
    def __init__(self, ee: EventEmitter):
        super(NightTracker, self).__init__()
        self.currentNight = 1
        self.maxNights = 4
        self.ee = ee
