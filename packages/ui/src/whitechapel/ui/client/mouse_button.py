from enum import IntEnum


class MouseButton(IntEnum):
    """pygame's mouse buttons the client answers."""

    left = 1  # press a button, pick a target (a search on a spot)
    right = 3  # an arrest on a spot
