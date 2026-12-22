"""Each population's PPO settings as a command's options: `--player-police-ppo-gae-lambda`,
`[player.police.ppo]` in a config file. A game's populations can need different
ones (a long game with one outcome at its end wants larger batches than a short one)."""

import argparse

from whitechapel.core.config_options import addOptions, optionsOf
from whitechapel.core.population import Population
from whitechapel.train.population_prefix import flagPrefix
from whitechapel.train.ppo_config import PPOConfig


def addPopulationPpoOptions(parser: argparse.ArgumentParser, population: Population) -> None:
    addOptions(parser, PPOConfig, prefix=_prefix(population))


def populationPpoOf(args: argparse.Namespace, population: Population) -> PPOConfig:
    """The population's PPO settings the options give (the defaults for those left out)."""
    return PPOConfig(**optionsOf(PPOConfig, args, prefix=_prefix(population)))


def _prefix(population: Population) -> str:
    return f"{flagPrefix(population)}-ppo"
