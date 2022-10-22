
#kill n83

#fixed policy path
#n43, n80,n63,n297.n384,n406,n408,n410,n419

from GameStateType import GameStateType
from Game import Game
from CorpseOnSideWalkState import CorpseOnSideWalkState
from StartMoveState import StartMoveState
from Game import Game
import GraphTraversal as gt
import networkx as nx
import random
class Jack:
    def __init__(self,game:Game):
        self.game=game
        self.trace=list()
        self.firstMove="V"
        # self.path= self.assembleFixedPath()
        self.path= self.assembleRandomPath()
        self.done=False

    def getPossibleStartLocations(self):
        return ["n40","n62","n298","n328","n356","n380","n381","n404"]

    def assembleFixedPath(self):
        return ["n40","n71","n63","n297","n384","n406","n408","n410","n419"]


    def assembleRandomPath(self,distanceMin=8,distanceMax=14):
        kill=random.choice(self.getPossibleStartLocations())
        pathMaxLength=random.choice(range(distanceMin,distanceMax))
        path=[kill]
        i=0
        while True:
            n=random.choice(list(nx.neighbors(self.game.gJack, path[-1])))
            if n not in path:
                path.append(n)
            if len(path)>=pathMaxLength:
                break;
            i+=1
            #restart if stuck
            if i>20:
                i=0
                path=[kill]

        return path
            




    #return true if jack was there
    def searchForJack(self,spotId):
        return spotId in self.trace


    #return true if jack is there
    def arrestJack(self,spotId):
        self.done=spotId==self.trace[-1]
        return self.done

    def step(self,game):
        # print("jack step..")
        if game.currentState.matches(GameStateType.START_MOVE_STATE):
            state: StartMoveState= game.currentState
            state.startMove(self.firstMove)
            game.changeState(state.getNextState())

        elif game.currentState.matches(GameStateType.CORPSE_ON_SIDE_WALK):
            state: CorpseOnSideWalkState = game.currentState
            state.placeKill(self.path[0])
            game.changeState(state.getNextState())
            self.trace.append(self.path[0])

        elif game.currentState.matches(GameStateType.ESCAPE_IN_THE_NIGHT):
            state: EscapeInTheNightState = game.currentState
            self.trace.append(self.path[len(self.trace)]) #move down the path
            state.nextNormal()
            # print(f"path:{self.path} , trace:{self.trace}")
            if self.path[-1] in self.trace:
                self.done=True #yay!
            if state.isDone():
                game.changeState(state.getNextState())




        



