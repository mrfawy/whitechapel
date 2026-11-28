from typing import Optional

from components.graph.BoardLocation import BoardLocation


class JackLocation(BoardLocation):
    """A spot (circle): where Jack can be."""

    label: Optional[str]
    marked: Optional[bool]
