from dataclasses import dataclass, field


@dataclass(frozen=True)
class BoardLocation:
    """A node of the board. Two locations are equal when they name the same node
    (`id`); the other fields describe it and take no part in comparing."""

    id: str
    idx: int = field(compare=False)
    x: float | None = field(default=None, compare=False)
    y: float | None = field(default=None, compare=False)
