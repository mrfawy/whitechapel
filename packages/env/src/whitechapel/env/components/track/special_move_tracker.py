from pymitter import EventEmitter

from whitechapel.env.components.track.move_kind import MoveKind
from whitechapel.env.events.game_events import NightAdvanced
from whitechapel.env.events.jack_events import JackMoved
from whitechapel.env.events.level_events import AlleyMovesIdentified, CoachMovesIdentified


class SpecialMoveTracker:
    """Jack's coach and alley tokens for the current night (rulebook pp. 19-20).

    Public information: the police see each token as it's used.
    """

    def __init__(self, events: EventEmitter):
        self.events = events
        self.coachLeft = 0
        self.alleyLeft = 0
        self.coachInProgress = False  # first coach leg done, second leg pending
        self.lastMoveKind = None  # public: the token (or none) on the move track
        events.on(CoachMovesIdentified.id, self.onCoachMovesIdentified)
        events.on(AlleyMovesIdentified.id, self.onAlleyMovesIdentified)
        events.on(NightAdvanced.id, self.onNightAdvanced)
        events.on(JackMoved.id, self.onJackMoved)

    def onCoachMovesIdentified(self, ev: CoachMovesIdentified):
        self.coachLeft = ev.count

    def onAlleyMovesIdentified(self, ev: AlleyMovesIdentified):
        self.alleyLeft = ev.count

    def onNightAdvanced(self, ev: NightAdvanced):
        self.coachInProgress = False
        self.lastMoveKind = None

    def onJackMoved(self, ev: JackMoved):
        self.lastMoveKind = ev.kind
        if ev.kind == MoveKind.alley:
            self.alleyLeft -= 1
        elif ev.kind == MoveKind.coach:  # the first leg spends the token; the second ends the ride
            self.coachLeft -= 0 if ev.secondCoachLeg else 1
            self.coachInProgress = not ev.secondCoachLeg
