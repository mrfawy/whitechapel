from GameState import GameState
from GameStateType import GameStateType
from Game import Game
import HuntingTheMonsterState as hm


class EscapeInTheNightState(GameState):
    def __init__(self, game: Game):
        GameState.__init__(self, game, GameStateType.ESCAPE_IN_THE_NIGHT)
        self.game.turn = "jack"


    def nextNormal(self):
        self.game.moveStep()
        self.done()
        self.setNextState(hm.HuntingTheMonsterState(self.game))

    def nextAlley(self):
        self.game.moveStep(isAlley=True)
        self.done()
        self.setNextState(hm.HuntingTheMonsterState(self.game))

    def nextCoach(self):
        self.game.moveStep(isCoach=True)
        self.done()
        self.setNextState(hm.HuntingTheMonsterState(self.game))
