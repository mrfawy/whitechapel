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
    jack = "jack"
    police_1 = "police-1"
    police_2 = "police-2"
    police_3 = "police-3"
    police_4 = "police-4"
    police_5 = "police-5"


class ActorActivated(Event):
    id = "game.actor.activate"

    def __init__(self, actorType: ActorType):
        super(ActorActivated, self).__init__(id)
        self.actorType = actorType
