from enum import Enum


class BeliefView(str, Enum):
    """Which police belief the board shows (the client's belief button cycles them)."""

    off = "off"
    location = "Jack's location"
    hideout = "hideout"

    def next(self) -> "BeliefView":
        order = list(BeliefView)
        return order[(order.index(self) + 1) % len(order)]
