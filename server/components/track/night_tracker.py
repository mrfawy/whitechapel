from pymitter import EventEmitter

from components.track.nights import LAST_NIGHT
from events.game_events import NightAdvanced


class NightTracker:
    def __init__(self, ee: EventEmitter):
        super().__init__()
        self.currentNight = 0
        self.ee = ee
        self.ee.on(NightAdvanced.id, self.onNightAdvanced)

    def isLastNight(self):
        return self.currentNight == LAST_NIGHT

    def onNightAdvanced(self, ev: NightAdvanced):
        self.currentNight = ev.night
