from typing import Protocol

from whitechapel.env.commands.command import Command


class SideActions(Protocol):
    """One side's actions: how many there are, and a command's index among them.
    The order is baked into every trained network: never reorder it."""

    @property
    def size(self) -> int: ...

    def encode(self, command: Command) -> int:
        """The command's action index; ValueError for a command of the other side."""
        ...
