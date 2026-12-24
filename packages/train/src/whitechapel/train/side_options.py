"""Each side's tables of settings as a command's options: PPO's
(`--police-ppo-gae-lambda`, `[police.ppo]` in a config file), a PPO run's
schedule (`--police-ppo-budget`, the same table), the auxiliary step's
(`--police-auxiliary-passes`, `[police.auxiliary]`) and an imitation's
(`--police-imitate-teacher`, `[police.imitate]`), each config's `table` after
the side (side_table.py). A game's two sides can need different ones (a long
game with one outcome at its end wants larger batches than a short one)."""

import argparse
from typing import TypeVar

from whitechapel.core.config_options import addOptions, optionsOf
from whitechapel.core.side import Side
from whitechapel.train.side_table import SideTable

Table = TypeVar("Table", bound=SideTable)


def addSideOptions(parser: argparse.ArgumentParser, config: type[SideTable], side: Side) -> None:
    addOptions(parser, config, prefix=_prefix(config, side), side=side.value, opponent=side.opponent.value)


def sideOptionsOf(config: type[Table], args: argparse.Namespace, side: Side) -> Table:
    """The side's settings of `config` the options give (the defaults for those left out)."""
    return config(**optionsOf(config, args, prefix=_prefix(config, side)))


def _prefix(config: type[SideTable], side: Side) -> str:
    return f"{side.value}-{config.table}"
