from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class PlayedEpisode:
    """An episode played to its end (core.play_episode): every action in order,
    with the side that took it, and each side's total reward."""

    actions: list[tuple[Any, int]]
    rewards: dict[Any, float]
