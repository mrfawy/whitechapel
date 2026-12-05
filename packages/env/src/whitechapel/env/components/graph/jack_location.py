from dataclasses import dataclass, field

from whitechapel.env.components.graph.board_location import BoardLocation


@dataclass(frozen=True)
class JackLocation(BoardLocation):
    """A spot (circle): where Jack can be."""

    label: str | None = field(default=None, compare=False)
    marked: bool | None = field(default=None, compare=False)
