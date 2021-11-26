from GameState import GameState
from GameStateType import GameStateType
from Game import Game
from PlacePoliceState import PlacePoliceState


class CorpseOnSideWalkState(GameState):
    def __init__(self, game: Game):
        GameState.__init__(self, game, GameStateType.CORPSE_ON_SIDE_WALK)
        self.kills = []
        self.maxKills = self.game.currentNight['killsLeft']

    def placeKill(self, spotId):
        if spotId not in self.kills and len(self.kills) < self.maxKills:
            self.game.addKill(spotId)
            self.kills.append(spotId)
            if len(self.kills) == self.maxKills:
                self.done()
                self.setNextState(PlacePoliceState(self.game))
