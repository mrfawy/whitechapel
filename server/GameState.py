from GameStateType import GameStateType


class GameState:
    def __init__(self, type: GameStateType):
        self.hasDone = False
        self.nextState = None
        self.type = type

    def matches(self, t: GameStateType) -> bool:
        return self.type == t

    def onEnter(self):
        pass

    def onExit(self):
        pass

    def done(self):
        self.hasDone = True

    def setNextState(self, s: "GameState"):
        self.nextState = s

    def isDone(self):
        return self.hasDone

    def getNextState(self):
        return self.nextState
