from enum import Enum


class Event:
    def __init__(self, id):
        super(Event, self).__init__()
        self.id = id


class GameReset(Event):
    id = "game.reset"

    def __init__(self):
        super(GameReset, self).__init__(id)


class ActorType(str, Enum):
    jack = "Jack"
    police = "Police"
    police_1 = "Police-1"
    police_2 = "Police-2"
    police_3 = "Police-3"
    police_4 = "Police-4"
    police_5 = "Police-5"


class ActorActivated(Event):
    id = "game.actor.activate"

    def __init__(self, actorType: ActorType):
        super(ActorActivated, self).__init__(id)
        self.actorType = actorType
