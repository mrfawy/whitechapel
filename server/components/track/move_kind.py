from enum import Enum


class MoveKind(str, Enum):
    """How Jack moved. Public: the police see the token on the move track (G4)."""

    normal = "normal"
    alley = "alley"
    coach = "coach"  # one leg; a coach ride is two consecutive coach legs
