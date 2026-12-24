"""A run's reward keys put in a game's reward settings (`Game.rewardsFor`): the
part every game's mapping shares, so a game says only which of its fields each
key is for a side."""

from collections.abc import Mapping
from dataclasses import replace
from typing import Any, TypeVar

from whitechapel.core.reward_settings import RewardSettings
from whitechapel.core.side import Side

Settings = TypeVar("Settings", bound=RewardSettings)  # a game's reward settings: a frozen dataclass


def rewardsWith(defaults: Settings, side: Side, settings: Mapping[str, Any], fields: Mapping[str, str]) -> Settings:
    """`defaults` with `settings` in their place: each key's field is `fields[key]`
    (the side's own field for a side's key, the same name for one of the whole
    game). ValueError for a key `fields` hasn't got: the side has no such reward."""
    unknown = sorted(set(settings) - set(fields))
    if unknown:
        raise ValueError(
            f"{side.value}'s rewards have no {', '.join(unknown)}: their keys are {', '.join(sorted(fields))}"
        )
    return replace(defaults, **{fields[key]: value for key, value in settings.items()})
