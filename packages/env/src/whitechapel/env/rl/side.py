from enum import Enum


class Side(str, Enum):
    """The two RL agents. A str enum, so it also works as a PettingZoo agent id."""

    jack = "jack"
    police = "police"

    @property
    def opponent(self) -> "Side":
        return Side.police if self is Side.jack else Side.jack
