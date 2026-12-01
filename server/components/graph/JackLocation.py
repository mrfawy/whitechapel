from components.graph.BoardLocation import BoardLocation


class JackLocation(BoardLocation):
    """A spot (circle): where Jack can be."""

    label: str | None
    marked: bool | None
