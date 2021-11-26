from GameState import GameState
from GameStateType import GameStateType
from EscapeInTheNightState import EscapeInTheNightState
from Game import Game


class PlacePoliceState(GameState):
    def __init__(self, game: Game):
        GameState.__init__(self, game, GameStateType.PLACE_POLICE)

    def placePolice(self, node):
        # if node is not replacing an existing police
        if node not in [p["node"] for p in self.game.getPoliceList()]:
            p = self.nextUnplacedPolice()
            p['node'] = node

        if self.nextUnplacedPolice() == None:
            self.isDone()
            self.setNextState(EscapeInTheNightState(self.game))

    def nextUnplacedPolice(self):
        return next(filter(lambda p: p["node"] == "", self.game.getPoliceList()), None)
