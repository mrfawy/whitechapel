from typing import Protocol, Self


class Side(Protocol):
    """One side of a two-sided game (Whitechapel's: Jack, the police). A game's
    sides are values of its own type; the trainer compares them, keys tables by
    them, and names them by `value` (in run names, checkpoints and registries)."""

    @property
    def value(self) -> str: ...

    @property
    def opponent(self) -> Self: ...
