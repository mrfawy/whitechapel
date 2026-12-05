import argparse

from whitechapel.core.config_arguments import knownWithConfig
from whitechapel.core.game import Game
from whitechapel.core.load_game import loadGame

GAME_HELP = 'the game to train: a registered name ("whitechapel", "toy") or "<module>:<class>"'


def gameOf(argv: list[str] | None, description: str | None = None) -> Game:
    """The game a training command's --game option names (typed, or in its --config file)."""
    finder = argparse.ArgumentParser(description=description, add_help=False)
    finder.add_argument("--game", required=True, help=GAME_HELP)
    spec = knownWithConfig(finder, argv).game
    try:
        return loadGame(spec)
    except ValueError as e:
        finder.error(str(e))


def addGameOption(parser: argparse.ArgumentParser) -> None:
    """--game in the command's own options, so --help lists it and a config file may set it."""
    parser.add_argument("--game", required=True, help=GAME_HELP)
