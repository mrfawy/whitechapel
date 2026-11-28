from typing import List

from pymitter import EventEmitter

from components.graph.JackLocation import JackLocation
from events.GameEvent import NightAdvanced
from events.JackEvent import ClueFound, EmptyFound, JackKilled
from events.PoliceEvent import ArrestFailed


class PublicRecordTracker:
    """What everyone at the table has seen: crime scenes and search results.

    Crime scenes stay on the board all game; clue markers, empty searches and
    failed arrests belong to the current night (rulebook p. 18).
    """

    def __init__(self, ee: EventEmitter):
        self.crimeScenesEarlier: List[JackLocation] = []
        self.resetNight()
        ee.on(NightAdvanced.id, self.onNightAdvanced)
        ee.on(JackKilled.id, lambda ev: self.crimeScenesTonight.append(ev.at))
        ee.on(ClueFound.id, lambda ev: self.cluesTonight.append(ev.at))
        ee.on(EmptyFound.id, lambda ev: self.emptyTonight.append(ev.at))
        ee.on(ArrestFailed.id, lambda ev: self.failedArrestsTonight.append(ev.at))

    def resetNight(self):
        self.crimeScenesTonight: List[JackLocation] = []
        self.cluesTonight: List[JackLocation] = []
        self.emptyTonight: List[JackLocation] = []
        self.failedArrestsTonight: List[JackLocation] = []

    def onNightAdvanced(self, ev: NightAdvanced):
        self.crimeScenesEarlier += self.crimeScenesTonight
        self.resetNight()
