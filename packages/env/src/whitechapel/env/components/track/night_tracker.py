from pymitter import EventEmitter

from whitechapel.env.components.track.nights import LAST_NIGHT
from whitechapel.env.events.game_events import NightAdvanced


class NightTracker:
    def __init__(self, events: EventEmitter):
        super().__init__()
        self.currentNight = 0
        self.events = events
        self.events.on(NightAdvanced.id, self.onNightAdvanced)

    def isLastNight(self):
        return self.currentNight == LAST_NIGHT

    def onNightAdvanced(self, ev: NightAdvanced):
        self.currentNight = ev.night
