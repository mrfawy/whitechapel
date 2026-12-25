"""The games the trainer's and the networks' tests train: the toy chase, as an
object and as a training command's --game option names it, and the toy
tic-tac-toe, the symmetric game that can end in a draw."""

from toychase.tictactoe_game import TicTacToeGame
from toychase.toy_game import ToyGame

GAME = ToyGame()
GAME_OPTION = ["--game", "toy"]  # the name the toy package registers the game under
TICTACTOE = TicTacToeGame()
TICTACTOE_OPTION = ["--game", "tictactoe"]
