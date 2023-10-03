from enum import Enum


class Event:
    def __init__(self, id):
        super(Event, self).__init__()
        self.id = id


class GameStarted(Event):
    id = "game.started"

    def __init__(self):
        super(GameStarted, self).__init__(id)
