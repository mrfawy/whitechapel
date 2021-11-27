from GameState import GameState
from GameStateType import GameStateType
from EscapeInTheNightState import EscapeInTheNightState
from Game import Game


class AlarmWhistlesState(GameState):
    def __init__(self, game: Game):
        GameState.__init__(self, game, GameStateType.ALARM_WHISTLES)
        self.game.turn = self.nextUnplacedPolice()["id"]

    def placePolice(self, node):
        # if node is not replacing an existing police
        if node not in [p["node"] for p in self.game.getPoliceList()]:
            p = self.nextUnplacedPolice()
            p['node'] = node
            if not self.nextUnplacedPolice():
                self.done()
                self.setNextState(EscapeInTheNightState(self.game))
            else:
                self.game.turn = self.nextUnplacedPolice()["id"]

    def nextUnplacedPolice(self):
        return next(filter(lambda p: not p["node"], self.game.getPoliceList()), None)
