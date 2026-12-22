from enum import Enum


class CountSide(str, Enum):
    """The two sides of CountGame."""

    first = "first"
    second = "second"

    @property
    def opponent(self) -> "CountSide":
        return CountSide.second if self == CountSide.first else CountSide.first
