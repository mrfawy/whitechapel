import logging
import sys


def logToConsole() -> None:
    """The training commands' output: their own log lines (the `training`
    loggers, INFO and up) as plain lines on stdout; the game engine's logging
    only from WARNING up (its INFO lines would come every game)."""
    logging.basicConfig(level=logging.WARNING, format="%(message)s", stream=sys.stdout)
    logging.getLogger("training").setLevel(logging.INFO)
