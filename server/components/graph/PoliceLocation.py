from components.graph.BoardLocation import BoardLocation


class PoliceLocation(BoardLocation):
    """A crossing: where an officer can be."""

    marked: bool | None

    def __hash__(self):
        return hash(self.id)
