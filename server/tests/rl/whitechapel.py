"""Whitechapel as the trainer sees it: as an object and as a training command's
--game option names it (the game's tests and the integration tests)."""

from rl.whitechapel_game import WhitechapelGame

GAME = WhitechapelGame()
GAME_OPTION = ["--game", "rl.whitechapel_game:WhitechapelGame"]
