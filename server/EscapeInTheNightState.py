from GameState import GameState
from GameStateType import GameStateType
from Game import Game
import HuntingTheMonsterState as hm
import StartMoveState as sm


class EscapeInTheNightState(GameState):
    def __init__(self, game: Game):
        GameState.__init__(self, game, GameStateType.ESCAPE_IN_THE_NIGHT)
        self.game.turn = "jack"

    def advanceNight(self):
        # take last step and declare night is over
        self.game.moveStep()
        self.game.advanceNight()
        self.done()
        self.setNextState(sm.StartMoveState(self.game))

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
