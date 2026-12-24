"""Each side's table of a run config as the training command's options, under
the side's name: `--police-start`, `--police-rewards-shaper`, `--police-ppo-budget`,
`--police-imitate-teacher`, `--police-auxiliary-passes`, `--police-actor-hidden`
(`[police]`, `[police.rewards]`, `[police.ppo]`, ... in a config file)."""

import argparse
from dataclasses import replace

from whitechapel.core.config_options import addOptions, optionsOf
from whitechapel.core.game import Game
from whitechapel.core.side import Side
from whitechapel.train.auxiliary_config import AuxiliaryConfig
from whitechapel.train.imitate_config import ImitateConfig
from whitechapel.train.network_options import addNetworkOptions, networkSpecOf
from whitechapel.train.ppo_budget import PPOBudget
from whitechapel.train.ppo_config import PPOConfig
from whitechapel.train.ppo_schedule import PPOSchedule
from whitechapel.train.reward_tables import rewardsOf
from whitechapel.train.run_side import RunSide
from whitechapel.train.side_options import addSideOptions, sideOptionsOf

TABLES = (PPOConfig, PPOBudget, PPOSchedule, ImitateConfig, AuxiliaryConfig)  # each side's tables of settings


def addRunSideOptions(parser: argparse.ArgumentParser, side: Side) -> None:
    """The side's table: its start, its tables of settings and its new network
    (its rewards are the game's, added with every side's: reward_tables.py)."""
    addOptions(parser, RunSide, prefix=side.value, side=side.value, opponent=side.opponent.value)
    for table in TABLES:
        addSideOptions(parser, table, side)
    addNetworkOptions(parser, f"a new {side.value} network's", prefix=side.value)


def runSideOf(game: Game, args: argparse.Namespace, side: Side) -> RunSide:
    """The side's table the options give, checked (a reward key the side hasn't got, a bad setting: ValueError)."""
    own = RunSide(**optionsOf(RunSide, args, prefix=side.value))
    return replace(
        own,
        rewards=rewardsOf(game, args, side),
        network=None if own.start else networkSpecOf(args, side.value),  # a checkpoint brings its own network
        ppo=sideOptionsOf(PPOConfig, args, side),
        schedule=replace(sideOptionsOf(PPOSchedule, args, side), budget=sideOptionsOf(PPOBudget, args, side).budget),
        imitate=sideOptionsOf(ImitateConfig, args, side),
        auxiliary=sideOptionsOf(AuxiliaryConfig, args, side),
    )
