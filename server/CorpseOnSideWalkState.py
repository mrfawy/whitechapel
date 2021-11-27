from GameState import GameState
from GameStateType import GameStateType
from Game import Game
import AlarmWhistlesState as aw


class CorpseOnSideWalkState(GameState):
    def __init__(self, game: Game):
        GameState.__init__(self, game, GameStateType.CORPSE_ON_SIDE_WALK)
        self.game.turn = "jack"
        self.kills = []
        self.maxKills = self.game.currentNight['killsLeft']

    def placeKill(self, spotId):
        if spotId not in self.kills and len(self.kills) < self.maxKills:
            self.game.addKill(spotId)
            self.kills.append(spotId)

            # jack consumes one move if kills >1 in third night
            if self.maxKills > 1 and len(self.kills) <= self.maxKills-1:
                self.game.advanceJack()

            if len(self.kills) == self.maxKills:
                self.done()
                self.setNextState(aw.AlarmWhistlesState(self.game))
