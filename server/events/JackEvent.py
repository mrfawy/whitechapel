from enum import Enum

from commands.JackCommands import JackLocation
from events.GameEvent import Event


class JackPlaced(Event):
    id = "jack.placed"

    def __init__(self, at: JackLocation):
        super(JackPlaced, self).__init__(id)
        self.at = at


class JackMoved(Event):
    id = "jack.moved"

    def __init__(self, to: JackLocation):
        super(JackMoved, self).__init__(id)
        self.to = to


class JackArrivedHideout(Event):
    def __init__(self):
        super(Event).__init__()


class JackHasNoValidMoves(Event):
    def __init__(self):
        super(Event).__init__()


class JackArrested(Event):
    def __init__(self):
        super(Event).__init__()
