"""Run a shaper selection (train/shaper_select/, doc/selectors.md): `make
shaper-select` runs the one packages/train/config/shaper_select.toml describes,
`make shaper-select ARGS=--report` prints its report. It resumes where it
stopped, the same name with the same shapers.

Its config is a run config (`make train`'s keys, doc/selectors.md "The run
config"), which every candidate's run shares, and the selector's own keys: its
name, the trained side's shapers to try, the baseline among them, and the runs
at a time. Each candidate's run is that run with `[<side>.rewards] shaper` set
to its shaper (so the file sets no shaper itself) and its label:

    name = "police-shapers-1"
    shapers = ["none", "pursuit", "formation"]
    baseline = "none"
    game = "whitechapel"
    side = "police"
    ...
    [police.ppo]
    budget = 150_000

Its folder, training/shaper_selections/<name>/: candidates/ (each finished
run's record), runs/ (their checkpoints), report.txt and curves.png.
"""

import argparse

from whitechapel.core.config_arguments import parseWithConfig
from whitechapel.core.config_options import addOptions, optionsOf
from whitechapel.core.game import Game
from whitechapel.core.reward_options import SHAPER
from whitechapel.train import train
from whitechapel.train.console import logToConsole, logToFile
from whitechapel.train.game_option import gameOf
from whitechapel.train.reward_tables import rewardKeysOf
from whitechapel.train.shaper_select.shaper_select import ShaperSelect
from whitechapel.train.shaper_select.shaper_select_config import ShaperSelectConfig


def main(argv: list[str] | None = None) -> None:
    logToConsole()
    game = gameOf(argv, __doc__)
    args = parseArgs(game, argv)
    try:
        selection = ShaperSelect(configOf(game, args), game)
        if args.report:
            print(selection.writeReport())
            return
        with logToFile(selection.folder / "shaper_select.log"):
            print(selection.run())
    except ValueError as e:
        raise SystemExit(str(e)) from e


def parseArgs(game: Game, argv: list[str] | None = None) -> argparse.Namespace:
    """A run config's options (train.addRunOptions) and the selector's own."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    train.addRunOptions(parser, game)
    addOptions(parser, ShaperSelectConfig)
    parser.add_argument("--report", action="store_true", help="print the report so far, and run nothing")
    return parseWithConfig(parser, argv)


def configOf(game: Game, args: argparse.Namespace) -> ShaperSelectConfig:
    """The selection the options describe: its run, read as the training
    command reads it, and each shaper's rewards, the game's with the run's
    reward keys and the shaper (a shaper the side has none of: ValueError)."""
    run = train.configOf(game, args)
    keys = rewardKeysOf(game, args, run.side)
    if SHAPER in keys:
        raise ValueError(
            f"a shaper selection sets [{run.side.value}.rewards] {SHAPER} for each candidate: list them in shapers"
        )
    options = optionsOf(ShaperSelectConfig, args)
    rewards = {shaper: game.rewardsFor(run.side, keys | {SHAPER: shaper}) for shaper in options["shapers"]}
    return ShaperSelectConfig(run=run, rewards=rewards, **options)


if __name__ == "__main__":
    main()
