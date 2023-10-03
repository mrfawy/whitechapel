from enum import Enum


class Event:
    def __init__(self, id):
        super(Event, self).__init__()
        self.id = id


class GameReset(Event):
    id = "game.reset"

    def __init__(self):
        super(GameReset, self).__init__(id)
