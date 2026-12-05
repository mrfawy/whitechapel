from enum import Enum


class PoliceActionKind(str, Enum):
    """What a police action does (env/rl/encoding.py): its blocks of action indices, in this order."""

    move = "move"  # the active officer to a crossing
    search = "search"  # a spot next to the active officer, for clues
    arrest = "arrest"  # Jack, at a spot next to the active officer
