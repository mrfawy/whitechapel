from enum import Enum


class BoardNodeKind(str, Enum):
    """Board node kinds: Jack moves between spots (circles), police between crossings."""

    spot = "spot"
    crossing = "crossing"
