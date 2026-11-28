from enum import Enum

from components.graph.JackLocation import JackLocation
from events.GameEvent import Event


class JackPlaced(Event):
    id = "jack.placed"

    def __init__(self, at: JackLocation):
        super(JackPlaced, self).__init__(id)
        self.at = at


class JackKilled(Event):
    id = "jack.killed"

    def __init__(self, at: JackLocation):
        super(JackKilled, self).__init__(id)
        self.at = at


class MoveKind(str, Enum):
    """How Jack moved. Public: the police see the token on the move track (G4)."""

    normal = "normal"
    alley = "alley"
    coach = "coach"  # one leg; a coach ride is two consecutive coach legs


class JackMoved(Event):
    id = "jack.moved"

    def __init__(self, to: JackLocation, kind: MoveKind = MoveKind.normal):
        super(JackMoved, self).__init__(id)
        self.to = to
        self.kind = kind


class JackSelectedHideout(Event):
    id = "jack.hideout.selected"

    def __init__(self, at: JackLocation):
        super(JackSelectedHideout, self).__init__(id)
        self.at = at


class JackArrivedHideout(Event):
    """Jack declared his escape on his hideout; the night ends (G6). Public."""

    id = "jack.hideout.arrived"

    def __init__(self, at: JackLocation):
        super(JackArrivedHideout, self).__init__(id)
        self.at = at


class JackHasNoValidMoves(Event):
    id = "jack.nomoves"

    def __init__(self):
        super(JackHasNoValidMoves, self).__init__(id)


class JackArrested(Event):
    id = "game.end.jacklost"

    def __init__(self):
        super(JackArrested, self).__init__(id)


class JackWon(Event):
    id = "game.end.jackwon"

    def __init__(self):
        super(JackWon, self).__init__(id)


class MoveAdvanced(Event):
    id = "game.move.advanced"

    def __init__(self):
        super(MoveAdvanced, self).__init__(id)


class EmptyFound(Event):
    id = "jack.empty"

    def __init__(self, at: JackLocation):
        super(EmptyFound, self).__init__(id)
        self.at = at


class ClueFound(Event):
    id = "jack.clue"

    def __init__(self, at: JackLocation):
        super(ClueFound, self).__init__(id)
        self.at = at
