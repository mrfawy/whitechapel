from enum import Enum


class Episode(str, Enum):
    """What one training episode is (doc/rl-review.md R6)."""

    night = "night"  # night 1 only: Jack escaping that night wins
    game = "game"  # the whole game, all four nights

    @property
    def singleNight(self) -> bool:
        return self == Episode.night
