"""The reward settings a learner's run played with, from its checkpoint's
record (the run's config, `config.rewards` of agents/checkpoint.py's meta: the
settings' fields as plain values, None for the game's defaults), so a replay
pays every step as the run's games paid it."""

from dataclasses import replace
from typing import Any

from whitechapel.agents.trained_policy import TrainedPolicy
from whitechapel.core.game import Game
from whitechapel.core.reward_settings import RewardSettings

CONFIG, REWARDS = "config", "rewards"  # a run's checkpoint's meta: its config, and the config's reward settings


def runRewards(game: Game, network: TrainedPolicy) -> RewardSettings:
    """The reward settings of the run that saved `network`: the game's defaults
    with the fields it recorded; ValueError for a checkpoint that records no
    run's config, or settings the game refuses."""
    config: Any = network.meta.get(CONFIG)
    if not isinstance(config, dict) or REWARDS not in config:
        raise ValueError(f"{network.path} records no run's reward settings: it wasn't saved by a training run")
    recorded = config[REWARDS]
    if recorded is None:
        return game.defaultRewards()
    try:
        return replace(game.defaultRewards(), **recorded)
    except TypeError as e:  # a field the game's settings don't have: another game's, or an older form
        raise ValueError(f"{network.path} records reward settings {game.name} can't take: {e}") from e
