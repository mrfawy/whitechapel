"""A game's reward keys as a command's options (core.reward_options.RewardOptions):
the whole game's in a top-level `[rewards]` table (`--rewards-outcome`), each
side's in its `[<side>.rewards]` table (`--police-rewards-shaper`), named without
the side. A run's rewards are the game's for its side (`Game.rewardsFor`), with
the keys given: refused at load when the game or the side has no such key."""

import argparse
from typing import Any

from whitechapel.core.config_options import addOptions, optionsOf
from whitechapel.core.game import Game
from whitechapel.core.reward_settings import RewardSettings
from whitechapel.core.side import Side

TABLE = "rewards"


def addRewardOptions(parser: argparse.ArgumentParser, game: Game) -> None:
    """The game's own reward keys, and each side's."""
    options = game.rewardOptions()
    addOptions(parser, options.shared, prefix=TABLE)
    for side in game.sides:
        addOptions(parser, options.side, prefix=_sidePrefix(side), side=side.value, opponent=side.opponent.value)


def rewardsOf(game: Game, args: argparse.Namespace, side: Side) -> RewardSettings:
    """The rewards of a run of `side`: the game's, with the keys the options give
    (the game's own and the side's; those left out keep their defaults)."""
    return game.rewardsFor(side, rewardKeysOf(game, args, side))


def rewardKeysOf(game: Game, args: argparse.Namespace, side: Side) -> dict[str, Any]:
    """The reward keys the options give a run of `side`, by field name: the
    game's own and the side's, those left out left out."""
    options = game.rewardOptions()
    given = optionsOf(options.shared, args, prefix=TABLE) | optionsOf(options.side, args, prefix=_sidePrefix(side))
    return {key: value for key, value in given.items() if value is not None}


def _sidePrefix(side: Side) -> str:
    return f"{side.value}-{TABLE}"
