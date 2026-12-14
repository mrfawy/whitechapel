"""Each side's PPO settings as a command's options: `--police-ppo-gae-lambda`,
`[police.ppo]` in a config file. A game's two sides can need different ones
(a long game with one outcome at its end wants larger batches than a short one)."""

import argparse

from whitechapel.core.config_options import addOptions, optionsOf
from whitechapel.core.side import Side
from whitechapel.train.ppo_config import PPOConfig


def addSidePpoOptions(parser: argparse.ArgumentParser, side: Side) -> None:
    addOptions(parser, PPOConfig, prefix=_prefix(side))


def sidePpoOf(args: argparse.Namespace, side: Side) -> PPOConfig:
    """The side's PPO settings the options give (the defaults for those left out)."""
    return PPOConfig(**optionsOf(PPOConfig, args, prefix=_prefix(side)))


def _prefix(side: Side) -> str:
    return f"{side.value}-ppo"
