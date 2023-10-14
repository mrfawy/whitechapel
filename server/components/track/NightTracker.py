from pymitter import EventEmitter
import logging

from events.GameEvent import NightAdvanced
from events.JackEvent import JackHasNoValidMoves


class NightTracker:
    def __init__(self, ee: EventEmitter):
        super(NightTracker, self).__init__()
        self.currentNight = 0
        self.maxNights = 4
        self.ee = ee
        self.ee.on(NightAdvanced.id, self.onNightAdvanced)

    def onNightAdvanced(self, ev: NightAdvanced):
        self.currentNight = ev.night
        if self.currentNight > self.maxNights:
            self.ee.emit(JackHasNoValidMoves.id, JackHasNoValidMoves())
