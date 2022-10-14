
#kill n83

#fixed policy path
#n43, n80,n63,n297.n384,n406,n408,n410,n419

from GameStateType import GameStateType
from Game import Game
from CorpseOnSideWalkState import CorpseOnSideWalkState
from StartMoveState import StartMoveState

class Jack:
    def __init__(self):
        self.trace=list()
        self.firstMove="V"
        self.kill="n40"
        self.path= ["n71","n63","n297","n384","n406","n408","n410","n419"]
        pass

    def getPossibleStartLocations(self):
        return ["n40","n62","n298","n328","n356","n380","n381","n404"]

    #return true if jack was there
    def searchForJack(self,spotId):
        return spotId in self.trace


    #return true if jack is there
    def arrestJack(self,spotId):
        return spotId==self.trace[-1]

    def step(self,game):
        if game.currentState.matches(GameStateType.START_MOVE_STATE):
            state: StartMoveState= game.currentState
            state.startMove(self.firstMove)
            game.changeState(state.getNextState())

        elif game.currentState.matches(GameStateType.CORPSE_ON_SIDE_WALK):
            state: CorpseOnSideWalkState = game.currentState
            state.placeKill(self.kill)
            game.changeState(state.getNextState())
            self.trace.append(self.kill)

        elif game.currentState.matches(GameStateType.ESCAPE_IN_THE_NIGHT):
            state: EscapeInTheNightState = game.currentState
            state.nextNormal()
            self.trace.append(self.path[len(self.trace)-1]) #move down the path
            if state.isDone():
                game.changeState(state.getNextState())




        pass

    def addKill(self,game):
        pass

    def performNextMove(self,game):
        pass

    def onSearchSpot(self,game): 
        pass
    def onArretSpot(self,game):
        pass
    def isDone(self,game):
        pass




