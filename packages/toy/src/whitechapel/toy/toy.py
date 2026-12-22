"""The games the trainer's and the networks' tests train, as objects and as a
training command's --game option names them: the toy chase (asymmetric: its
runners and chasers are two populations) and Connect Four (symmetric: one
population plays both seats)."""

from whitechapel.core.population import populationsOf
from whitechapel.toy.connect_four.connect_four_game import ConnectFourGame
from whitechapel.toy.toy_game import ToyGame

GAME = ToyGame()
GAME_OPTION = ["--game", "toy"]  # the name the toy package registers the game under
RUNNERS, CHASERS = populationsOf(GAME)  # player.runner, player.chaser

CONNECT_FOUR = ConnectFourGame()
CONNECT_FOUR_OPTION = ["--game", "connect_four"]
(PLAYERS,) = populationsOf(CONNECT_FOUR)  # player: both seats
