from GameState import GameState
from GameStateType import GameStateType
from CluesAndSuspicionState import CluesAndSuspicionState
from Game import Game


class HuntingTheMonsterState(GameState):
    def __init__(self, game: Game):
        self.isDone = False
        self.next = None
        self.moved = []
        GameState.__init__(self, game, GameStateType.HUNTING_THE_MONSTER)

    def isDone(self):
        len(self.moved) == len(self.game.getPoliceList())

    def nextState(self):
        return CluesAndSuspicionState(self.game)
