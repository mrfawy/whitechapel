from GameStateType import GameStateType
class Police:
    def __init__(self):
        self.initialSpot="n151"
        pass

    #return true if jack was there
    def searchForJack(self,spotId):
        return spotId in self.trace


    #return true if jack is there
    def arrestJack(self.spotId):
        return spotId==self.trace[-1]

    def step(self,game):
        if game.currentState.matches(GameStateType.ALARM_WHISTLES):
            state: StartMoveState= game.currentState
            p = state.placePolice("n151")
            if state.isDone():
                game.changeState(state.getNextState())




        pass
