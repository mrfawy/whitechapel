from GameState import GameState
from GameStateType import GameStateType
import CluesAndSuspicionState as cs
from Game import Game
import GraphTraversal as gt
import StartMoveState as sm

class HuntingTheMonsterState(GameState):
    def __init__(self, game: Game):
        GameState.__init__(self, game, GameStateType.HUNTING_THE_MONSTER)
        self.moved = []
        self.game.turn = self.nextUnmovedPolice()["id"]
        self.game.highlightedCrossings = self.adjacentCrossings()

    def advanceNight(self):
        self.game.advanceNight()
        self.done()
        self.setNextState(sm.StartMoveState(self.game))


    def movePolice(self, node):
        if node in self.adjacentCrossings():
            p = self.game.getPoliceList()[len(self.moved)]
            p["node"] = node
            self.moved.append(node)

        #don't move to existing police position , just stand still
        elif node in [p["node"] for p in self.game.getPoliceList()]: #police positions
            self.moved.append(node)

        else:
            print(
                f"invalid move ignored,skipping...:{node},{self.adjacentCrossings()},{self.moved}")
            self.moved.append(node)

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

    def adjacentCrossings(self, fromCross=None):
        if not fromCross:
            fromCross = self.nextUnmovedPolice()["node"]
        adj = gt.getAdjacentCrossingsFromCrossing(self.game.gPolice, fromCross)

        # allow police to move to same spot where he is
        adj.append(fromCross)
        return adj
