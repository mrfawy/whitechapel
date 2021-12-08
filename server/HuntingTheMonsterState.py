from GameState import GameState
from GameStateType import GameStateType
import CluesAndSuspicionState as cs
from Game import Game
import GraphTraversal as gt


class HuntingTheMonsterState(GameState):
    def __init__(self, game: Game):
        GameState.__init__(self, game, GameStateType.HUNTING_THE_MONSTER)
        self.moved = []
        self.game.turn = self.nextUnmovedPolice()["id"]
        self.game.highlightedCrossings = self.adjacentCrossings()

    def adjacentCrossings(self, fromCross=None):
        if not fromCross:
            fromCross = self.nextUnmovedPolice()["node"]
        adj = gt.getAdjacentCrossingsFromCrossing(self.game.gPolice, fromCross)
        # don't place on occupied police spot
        policePositions = [p["node"] for p in self.game.getPoliceList()]
        adj = list(filter(lambda x: x not in policePositions, adj))
        # allow police to move to same spot where he is
        adj.append(self.nextUnmovedPolice()["node"])
        return adj

    def movePolice(self, node):
        if node in self.adjacentCrossings() and node not in self.moved:
            p = self.game.getPoliceList()[len(self.moved)]
            p["node"] = node
            self.moved.append(node)
        else:
            print(
                f"invalid move ignored:{node},{self.adjacentCrossings()},{self.moved}")

        if self.nextUnmovedPolice():
            self.game.turn = self.nextUnmovedPolice()["id"]
            self.game.highlightedCrossings = self.adjacentCrossings()
        else:
            self.game.highlightedCrossings = None
            self.done()
            self.setNextState(cs.CluesAndSuspicionState(self.game))

    def nextUnmovedPolice(self):
        if len(self.moved) >= len(self.game.getPoliceList()):
            return None
        else:
            return self.game.getPoliceList()[len(self.moved)]
