"""A run config's table read as the run it describes, as `make train` reads
its file: a study's run jobs and its constraints are both such tables."""

import argparse
from typing import Any

from thoth.core.config_arguments import parsedTable
from thoth.core.game import Game
from thoth.train import train
from thoth.train.train_config import TrainConfig


def runConfig(game: Game, table: dict[str, Any]) -> TrainConfig:
    """The run the table describes (a key a run config hasn't got, a bad value: ValueError)."""
    parser = argparse.ArgumentParser(prog="a run config")
    train.addRunOptions(parser, game)
    return train.configOf(game, parsedTable(parser, table))
