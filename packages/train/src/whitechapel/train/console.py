import logging
import sys
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path


def logToConsole() -> None:
    """The training commands' output: their own log lines (the `whitechapel.train`
    loggers, INFO and up) as plain lines on stdout; the game engine's logging
    only from WARNING up (its INFO lines would come every game)."""
    logging.basicConfig(level=logging.WARNING, format="%(message)s", stream=sys.stdout)
    logging.getLogger("whitechapel.train").setLevel(logging.INFO)


@contextmanager
def logToFile(path: Path) -> Iterator[None]:
    """The same lines appended to `path` too while it lasts, so a run in a
    detached session leaves its log (and its crash) behind."""
    path.parent.mkdir(parents=True, exist_ok=True)
    handler = logging.FileHandler(path)
    handler.setFormatter(logging.Formatter("%(message)s"))
    root = logging.getLogger()
    root.addHandler(handler)
    try:
        yield
    finally:
        root.removeHandler(handler)
        handler.close()
