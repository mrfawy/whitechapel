from enum import Enum


class MarkShape(str, Enum):
    """How a mark on the board is drawn."""

    dot = "dot"  # filled, with an outline
    ring = "ring"  # a ring with a dark edge on both sides
    belief = "belief"  # a see-through disc
