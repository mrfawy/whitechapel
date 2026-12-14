from enum import Enum


class ActorType(str, Enum):
    """Who acts: Jack or one of the five officers."""

    jack = "jack"
    police_1 = "Police-1"
    police_2 = "Police-2"
    police_3 = "Police-3"
    police_4 = "Police-4"
    police_5 = "Police-5"

    @property
    def number(self) -> int:
        """An officer's number, as on the board (1 to 5); Jack has none (ValueError)."""
        if self not in OFFICERS:
            raise ValueError(f"{self.value} is no officer")
        return OFFICERS.index(self) + 1


# the five officers, in the order they act (1 to 5)
OFFICERS = (ActorType.police_1, ActorType.police_2, ActorType.police_3, ActorType.police_4, ActorType.police_5)


def officersBefore(actor: ActorType) -> tuple[ActorType, ...]:
    """The officers who act before this one in a turn (none before officer 1, and none for Jack)."""
    return OFFICERS[: OFFICERS.index(actor)] if actor in OFFICERS else ()
