"""Names shared across the RL layer."""

from enum import Enum, IntEnum


class Side(str, Enum):
    """The two RL agents. A str enum, so it also works as a PettingZoo agent id."""

    jack = "jack"
    police = "police"

    @property
    def opponent(self) -> "Side":
        return Side.police if self is Side.jack else Side.jack


class Outcome(IntEnum):
    """How an episode ended. Ints, because training libraries stack infos as numbers."""

    JACK_ESCAPED = 1  # declared his escape on the last night
    JACK_ARRESTED = 2
    JACK_OUT_OF_MOVES = 3  # or no legal move left
    JACK_ESCAPED_NIGHT = 4  # single-night mode: got home tonight

    @property
    def jackWon(self) -> bool:
        return self in (Outcome.JACK_ESCAPED, Outcome.JACK_ESCAPED_NIGHT)
