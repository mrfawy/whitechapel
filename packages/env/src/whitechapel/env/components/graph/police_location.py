from dataclasses import dataclass, field

from whitechapel.env.components.graph.board_location import BoardLocation


@dataclass(frozen=True)
class PoliceLocation(BoardLocation):
    """A crossing: where an officer can be."""

    marked: bool | None = field(default=None, compare=False)
