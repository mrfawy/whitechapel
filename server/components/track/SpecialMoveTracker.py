from pymitter import EventEmitter

from events.GameEvent import NightAdvanced
from events.JackEvent import JackMoved, MoveKind
from events.LevelEvent import AlleyMovesIdentified, CoachMovesIdentified


class SpecialMoveTracker:
    """Jack's coach and alley tokens for the current night (rulebook pp. 19-20).

    Public information: the police see each token as it's used.
    """

    def __init__(self, ee: EventEmitter):
        self.ee = ee
        self.coachLeft = 0
        self.alleyLeft = 0
        self.coachInProgress = False  # first coach leg done, second leg pending
        ee.on(CoachMovesIdentified.id, self.onCoachMovesIdentified)
        ee.on(AlleyMovesIdentified.id, self.onAlleyMovesIdentified)
        ee.on(NightAdvanced.id, self.onNightAdvanced)
        ee.on(JackMoved.id, self.onJackMoved)

    def onCoachMovesIdentified(self, ev: CoachMovesIdentified):
        self.coachLeft = ev.count

    def onAlleyMovesIdentified(self, ev: AlleyMovesIdentified):
        self.alleyLeft = ev.count

    def onNightAdvanced(self, ev: NightAdvanced):
        self.coachInProgress = False

    def onJackMoved(self, ev: JackMoved):
        if ev.kind == MoveKind.alley:
            self.alleyLeft -= 1
        elif ev.kind == MoveKind.coach:
            if self.coachInProgress:
                self.coachInProgress = False
            else:
                self.coachLeft -= 1
                self.coachInProgress = True
