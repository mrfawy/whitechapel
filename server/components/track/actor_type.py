from enum import Enum


class ActorType(str, Enum):
    """Who acts: Jack or one of the five officers."""

    jack = "jack"
    police_1 = "Police-1"
    police_2 = "Police-2"
    police_3 = "Police-3"
    police_4 = "Police-4"
    police_5 = "Police-5"
