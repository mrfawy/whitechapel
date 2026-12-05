"""The game the trainer's and the networks' tests train: the toy chase, as an
object and as a training command's --game option names it."""

from tests.toy.toy_game import ToyGame

GAME = ToyGame()
GAME_OPTION = ["--game", "tests.toy.toy_game:ToyGame"]
