from dataclasses import dataclass
from typing import ClassVar

from whitechapel.env.events.event import Event


@dataclass(frozen=True)
class CoachMovesIdentified(Event):
    id: ClassVar[str] = "game.level.coach.identify"

    count: int


@dataclass(frozen=True)
class AlleyMovesIdentified(Event):
    id: ClassVar[str] = "game.level.alley.identify"

    count: int


@dataclass(frozen=True)
class MoveTrackSet(Event):
    id: ClassVar[str] = "game.level.move.set"

    idx: int
