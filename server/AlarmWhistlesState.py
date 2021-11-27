from GameState import GameState
from GameStateType import GameStateType
import EscapeInTheNightState as en
from Game import Game


class AlarmWhistlesState(GameState):
    def __init__(self, game: Game):
        GameState.__init__(self, game, GameStateType.ALARM_WHISTLES)
        self.placed = []
        self.game.turn = self.nextUnplacedPolice()["id"]

    def placePolice(self, node):
        # if node is not replacing an existing police
        if node not in self.placed:
            p = self.nextUnplacedPolice()
            p['node'] = node
            self.placed.append(node)
            if not self.nextUnplacedPolice():
                self.done()
                self.setNextState(en.EscapeInTheNightState(self.game))
            else:
                self.game.turn = self.nextUnplacedPolice()["id"]

    def nextUnplacedPolice(self):
        if len(self.placed) >= len(self.game.getPoliceList()):
            return None
        else:
            return self.game.getPoliceList()[len(self.placed)]
