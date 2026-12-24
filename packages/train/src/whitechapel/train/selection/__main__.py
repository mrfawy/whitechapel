"""Run a selection (train/selection/, doc/selectors.md): `make select
ARGS="--config packages/train/config/selections/<name>.toml"` runs the one the
file describes, or resumes it (the same name with the same values); `--report`
after it prints its report so far and runs nothing.

Its config is a run config (`make train`'s keys, doc/selectors.md "The run
config"), which every candidate's run shares, and the selector's own keys: the
kind of selector, the selection's name, the values its kind's key takes, the
baseline among them (by label) and the runs at a time:

    selector = "shaper"
    name = "police-shapers-1"
    values = ["none", "pursuit", "formation"]
    baseline = "none"
    game = "whitechapel"
    side = "police"
    ...
    [police.ppo]
    budget = 150_000

Its folder, training/selections/<name>/: selection.json (its seed and values),
candidates/ (each finished trial's record), preparations/ (each finished
preparation's), runs/ (their checkpoints), report.txt and curves.png.
"""

import argparse
from pathlib import Path

from whitechapel.core.config_arguments import parseWithConfig
from whitechapel.core.config_options import addOptions
from whitechapel.core.game import Game
from whitechapel.train import train
from whitechapel.train.console import logToConsole, logToFile
from whitechapel.train.game_option import gameOf
from whitechapel.train.selection.selector import Selector
from whitechapel.train.selection.selector_keys import SelectorKeys
from whitechapel.train.selection.selector_registry import SELECTORS
from whitechapel.train.train_request import TrainRequest
from whitechapel.train.trainer import Trainer


def main(argv: list[str] | None = None) -> None:
    logToConsole()
    game = gameOf(argv, __doc__)
    args = parseArgs(game, argv)
    try:
        selector = selectorOf(game, args)
        if args.report:
            print(selector.writeReport())
            return
        with logToFile(selector.folder / "selection.log"):
            print(selector.run())
    except ValueError as e:
        raise SystemExit(str(e)) from e


def parseArgs(game: Game, argv: list[str] | None = None) -> argparse.Namespace:
    """A run config's options (train.addRunOptions) and the selector's own."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    train.addRunOptions(parser, game)
    addOptions(parser, SelectorKeys)
    parser.add_argument("--report", action="store_true", help="print the report so far, and run nothing")
    return parseWithConfig(parser, argv)


def selectorOf(
    game: Game,
    args: argparse.Namespace,
    *,
    trainer: Trainer[TrainRequest] = train.run,
    preparer: Trainer[TrainRequest] | None = None,
    root: Path | None = None,
) -> Selector:
    """The selection the options describe, by the kind its `selector` key names
    (one the registry hasn't got: ValueError naming those it has)."""
    return SELECTORS.selector(args.selector)(game, args, trainer=trainer, preparer=preparer, root=root)


if __name__ == "__main__":
    main()
