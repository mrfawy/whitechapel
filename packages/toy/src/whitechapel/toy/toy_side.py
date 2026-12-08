from enum import Enum


class ToySide(str, Enum):
    """The toy game's sides; a str enum, so it is also a PettingZoo agent id."""

    runner = "runner"
    chaser = "chaser"

    @property
    def opponent(self) -> "ToySide":
        return ToySide.chaser if self is ToySide.runner else ToySide.runner
