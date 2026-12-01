from pymitter import EventEmitter

from events.game_events import NightAdvanced


class NightTracker:
    def __init__(self, ee: EventEmitter):
        super().__init__()
        self.currentNight = 0
        self.maxNights = 3
        self.ee = ee
        self.ee.on(NightAdvanced.id, self.onNightAdvanced)

    def isLastNight(self):
        return self.currentNight == self.maxNights

    def onNightAdvanced(self, ev: NightAdvanced):
        self.currentNight = ev.night
