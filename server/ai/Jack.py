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
    def __init__(self, game: Game, fromPolicy=True):
        self.game = game
        self.trace = list()
        self.firstMove = "V"
        self.goal = None
        # self.path = self.assembleFixedPath()
        self.kills=list()
        self.path = self.assembleRandomPath()
        self.fromPolicy = fromPolicy
        self.done = False
        self.win = False

    def assembleFixedPath(self):
        return ["n40", "n71", "n63", "n297", "n384", "n406", "n408", "n410", "n419"]

    def assembleRandomPath(self, distanceMin=7, distanceMax=14):
        kill = random.choice([n for n in self.game.getPossibleStartLocations()if n not in self.kills])
        pathMaxLength = random.choice(range(distanceMin, distanceMax))
        path = [kill]

        while not self.goal:
            target = random.choice([v for v in self.game.gJack.nodes])
            path = nx.shortest_path(self.game.gJack, path[0], target)
            if len(path) >= distanceMin and len(path) <= distanceMax:
                self.goal = path[-1]

        self.kills.append(path[0])
        return path

    # return true if jack was there
    def searchForJack(self, spotId):
        return spotId in self.trace

    # return true if jack is there
    def arrestJack(self, spotId):
        self.done = spotId == self.trace[-1]
        return self.done

    def step(self, actionDict, game):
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
                    moveTo = self.path[len(self.trace)]
                    self.trace.append(moveTo)  # move down the path

                state.nextNormal()
                # self.verifyCandidates()

                if self.path[-1] in self.trace:
                    self.done = True  # yay!
                    self.win = True
                    self.game.advanceNight()
                elif state.isDone():
                    game.changeState(state.getNextState())
            else:
                self.done = True  # ran out of moves :(
        else:
            raise Exception("Invalid step/ turn for jack!")

    def asLabel(self, nodes):
        return [self.game.g.nodes[node]["label"] for node in nodes]

    def verifyCandidates(self):
        if self.trace[-1] not in [c["node"] for c in self.game.getCandidates()]:
            print(
                f"goal:{self.asLabel([self.goal])} , trace:{self.asLabel(self.trace)}<-->{self.asLabel([c['node']for c in  self.game.getCandidates()])}"
            )
            assert False

    def reset(self):
        self.done = False
        self.win = False
        self.trace = list()
        self.path=self.assembleRandomPath()
