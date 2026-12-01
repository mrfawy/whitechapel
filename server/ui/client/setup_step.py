from enum import Enum


class SetupStep(str, Enum):
    """Where a night's setup stands as it's clicked in (`SetupDraft.step`), in order."""

    officers = "officers"  # the five officers' crossings, officer 1 first
    murders = "murders"  # the murder spot(s)
    hideout = "hideout"  # Jack's hideout (night 1, when the engine knows Jack)
    time = "time"  # the Time of the Crime
    confirm = "confirm"  # all entered: confirm it
