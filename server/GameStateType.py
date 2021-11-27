from enum import IntEnum


class GameStateType(IntEnum):
    START_MOVE_STATE = 1
    CORPSE_ON_SIDE_WALK = 2
    ALARM_WHISTLES = 3
    ESCAPE_IN_THE_NIGHT = 4
    HUNTING_THE_MONSTER = 5
    CLUES_AND_SUSPICION = 6
