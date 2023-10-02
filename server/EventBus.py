from pymitter import EventEmitter

from Game import Game


class Event:
    def __init__(self):
        super(Event).__init__()


class JackArrivedHideout(Event):
    def __init__(self):
        super(Event).__init__()


class JackHasNoValidMoves(Event):
    def __init__(self):
        super(Event).__init__()


class JackArrested(Event):
    def __init__(self):
        super(Event).__init__()


class GameEnd(Event):
    def __init__(self, jackWon: bool):
        super(Event).__init__()
        self.hasJackWon = jackWon


class PoliceLocation:
    def __init__(self):
        super(Event).__init__()
        self.domain = []  # 300 crossings values

    def getPossibleValues(self):
        return len(self.domain)


class JackLocation:
    def __init__(self):
        super(Event).__init__()
        self.domain = []  # 195 values

    def getPossibleValues(self):
        return len(self.domain)


class PoliceMoved(Event):
    def __init__(self, policeActor, to: PoliceLocation):
        super(Event).__init__()
        self.to = to
        self.policeActor = policeActor


class JackMoved(Event):
    def __init__(self, to: JackLocation):
        super(Event).__init__()
        self.to = to


# @eb.on(JackMoved)
# def handler1(arg):
#     print("handler1 called with", arg)


if __name__ == "__main__":
    g = Game("1", None)
