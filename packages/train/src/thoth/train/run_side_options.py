"""Each side's table of a run config as the training command's options, under
the side's name: `--police-start`, `--police-rewards-shaper`, `--police-ppo-budget`,
`--police-imitate-teacher`, `--police-auxiliary-passes`, `--police-actor-hidden`
(`[police]`, `[police.rewards]`, `[police.ppo]`, ... in a config file)."""

import argparse
from dataclasses import replace

from thoth.core.config_options import addOptions, optionsOf
from thoth.core.game import Game
from thoth.core.side import Side
from thoth.train.auxiliary_config import AuxiliaryConfig
from thoth.train.imitate_config import ImitateConfig
from thoth.train.network_options import addNetworkOptions, networkSpecOf
from thoth.train.ppo_budget import PPOBudget
from thoth.train.ppo_config import PPOConfig
from thoth.train.ppo_patience import PPOPatience
from thoth.train.ppo_schedule import PPOSchedule
from thoth.train.reward_tables import rewardsOf
from thoth.train.run_side import RunSide
from thoth.train.side_options import addSideOptions, sideOptionsOf

# each side's tables of settings
TABLES = (PPOConfig, PPOBudget, PPOPatience, PPOSchedule, ImitateConfig, AuxiliaryConfig)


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
        schedule=replace(
            sideOptionsOf(PPOSchedule, args, side),
            budget=sideOptionsOf(PPOBudget, args, side).budget,
            patience=sideOptionsOf(PPOPatience, args, side).patience,
        ),
        imitate=sideOptionsOf(ImitateConfig, args, side),
        auxiliary=sideOptionsOf(AuxiliaryConfig, args, side),
    )
