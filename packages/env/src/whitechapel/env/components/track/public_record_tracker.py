from pymitter import EventEmitter

from whitechapel.env.components.graph.jack_location import JackLocation
from whitechapel.env.events.game_events import NightAdvanced
from whitechapel.env.events.jack_events import ClueFound, EmptyFound, JackKilled
from whitechapel.env.events.police_events import ArrestFailed


class PublicRecordTracker:
    """What everyone at the table has seen: crime scenes and search results.

    Crime scenes stay on the board all game; clue markers, empty searches and
    failed arrests belong to the current night (rulebook p. 18).
    """

    def __init__(self, events: EventEmitter):
        self.crimeScenesEarlier: list[JackLocation] = []
        self.resetNight()
        events.on(NightAdvanced.id, self.onNightAdvanced)
        events.on(JackKilled.id, lambda ev: self.crimeScenesTonight.append(ev.at))
        events.on(ClueFound.id, lambda ev: self.cluesTonight.append(ev.at))
        events.on(EmptyFound.id, lambda ev: self.emptyTonight.append(ev.at))
        events.on(ArrestFailed.id, lambda ev: self.failedArrestsTonight.append(ev.at))

    def resetNight(self):
        self.crimeScenesTonight: list[JackLocation] = []
        self.cluesTonight: list[JackLocation] = []
        self.emptyTonight: list[JackLocation] = []
        self.failedArrestsTonight: list[JackLocation] = []

    def onNightAdvanced(self, ev: NightAdvanced):
        self.crimeScenesEarlier += self.crimeScenesTonight
        self.resetNight()
