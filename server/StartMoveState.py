from GameState import GameState
from GameStateType import GameStateType
from Game import Game
from CorpseOnSideWalkState import CorpseOnSideWalkState


class StartMoveState(GameState):
    def __init__(self, game: Game):
        GameState.__init__(self, game, GameStateType.START_MOVE_STATE)
        self.game.turn = "jack"

    def startMove(self, moveId):
        self.game.startMove(moveId)
        self.done()
        self.setNextState(CorpseOnSideWalkState(self.game))
