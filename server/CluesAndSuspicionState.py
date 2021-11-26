from GameState import GameState
from GameStateType import GameStateType
from Game import Game


class CluesAndSuspicionState(GameState):
    def __init__(self, game: Game):
        GameState.__init__(self, game, GameStateType.ESCAPE_IN_THE_NIGHT)
