# fixed policy path
# n43, n80,n63,n297.n384,n406,n408,n410,n419

from GameStateType import GameStateType
from Game import Game
from CorpseOnSideWalkState import CorpseOnSideWalkState
from StartMoveState import StartMoveState
from Game import Game
import GraphTraversal as gt
import networkx as nx
import random
import GraphLoader as gl

class Jack:
    def __init__(self, game: Game,fromPolicy):
        self.game = game
        self.trace = list()
        self.firstMove = "V"
        self.goal = None
        # self.path = self.assembleFixedPath()
        self.path = self.assembleRandomPath()
        self.fromPolicy=fromPolicy
        self.done = False
        self.win = False

    def assembleFixedPath(self):
        return ["n40", "n71", "n63", "n297", "n384", "n406", "n408", "n410", "n419"]

    def assembleRandomPath(self, distanceMin=8, distanceMax=14):
        kill = random.choice(self.game.getPossibleStartLocations())
        pathMaxLength = random.choice(range(distanceMin, distanceMax))
        path = [kill]

        # resume to old goal at subsequent nights
        if self.goal:
            path = nx.shortest_path(self.game.gJack, path[0], self.goal)

        # construct new path
        else:
            i = 0
            while True:
                n = random.choice(list(nx.neighbors(self.game.gJack, path[-1])))
                if n not in path:
                    path.append(n)
                if len(path) >= pathMaxLength:
                    break
                i += 1
                # restart if stuck
                if i > 20:
                    i = 0
                    path = [kill]

            self.goal = path[-1]
        return path

    # return true if jack was there
    def searchForJack(self, spotId):
        return spotId in self.trace

    # return true if jack is there
    def arrestJack(self, spotId):
        self.done = spotId == self.trace[-1]
        return self.done

    def step(self,actionDict, game):
        assert game.turn == "jack"
        # print("jack step..")
        if game.currentState.matches(GameStateType.START_MOVE_STATE):
            state: StartMoveState = game.currentState
            state.startMove(self.firstMove)
            assert state.isDone
            game.changeState(state.getNextState())

        elif game.currentState.matches(GameStateType.CORPSE_ON_SIDE_WALK):
            state: CorpseOnSideWalkState = game.currentState
            state.placeKill(self.path[0])
            self.trace.append(self.path[0])  # move down the path
            assert state.isDone
            game.changeState(state.getNextState())

        elif game.currentState.matches(GameStateType.ESCAPE_IN_THE_NIGHT):
            state: EscapeInTheNightState = game.currentState
            if self.game.getMovesLeft() > 0:
                if self.fromPolicy:
                    moveTo = gl.idxtoNode(self.game.gJack, actionDict[self.game.turn])
                    self.trace.append(moveTo)  # move down the path
                    # print(f"JACK trace:{self.trace}")
                else:
                    self.trace.append(self.path[len(self.trace)])  # move down the path
                state.nextNormal()
                # assert self.trace[-1] in [c["node"] for c in game.getCandidates()]
                if self.path[-1] in self.trace:
                    # print(f"path:{self.path} , trace:{self.trace}")
                    self.done = True  # yay!
                    self.win = True
                    self.game.advanceNight()
                elif state.isDone():
                    game.changeState(state.getNextState())
            else:
                self.done = True  # ran out of moves :(
        else:
            raise Exception("Invalid step/ turn for jack!")

    def reset(self):
        self.done = False
        self.win = False
        self.trace = list()
