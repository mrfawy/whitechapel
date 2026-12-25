from enum import Enum


class PlayerKind(str, Enum):
    """A scripted bot, or a trained network (a checkpoint)."""

    bot = "bot"
    network = "network"
