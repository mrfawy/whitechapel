from dataclasses import dataclass
from typing import ClassVar

from whitechapel.env.components.graph.jack_location import JackLocation
from whitechapel.env.components.track.move_kind import MoveKind
from whitechapel.env.events.event import Event


@dataclass(frozen=True)
class JackPlaced(Event):
    id: ClassVar[str] = "jack.placed"

    at: JackLocation


@dataclass(frozen=True)
class JackKilled(Event):
    id: ClassVar[str] = "jack.killed"

    at: JackLocation


@dataclass(frozen=True)
class JackMoved(Event):
    id: ClassVar[str] = "jack.moved"

    to: JackLocation | None  # None: a reported Jack, his position unknown
    kind: MoveKind = MoveKind.normal
    secondCoachLeg: bool = False  # public: the second square of a coach ride (rulebook p. 19)


@dataclass(frozen=True)
class JackSelectedHideout(Event):
    id: ClassVar[str] = "jack.hideout.selected"

    at: JackLocation


@dataclass(frozen=True)
class JackArrivedHideout(Event):
    """Jack declared his escape on his hideout; the night ends (rulebook pp. 16, 18). Public."""

    id: ClassVar[str] = "jack.hideout.arrived"

    at: JackLocation | None  # None: a reported Jack


@dataclass(frozen=True)
class JackHasNoValidMoves(Event):
    id: ClassVar[str] = "jack.nomoves"


@dataclass(frozen=True)
class JackArrested(Event):
    id: ClassVar[str] = "game.end.jacklost"


@dataclass(frozen=True)
class MoveAdvanced(Event):
    id: ClassVar[str] = "game.move.advanced"


@dataclass(frozen=True)
class EmptyFound(Event):
    id: ClassVar[str] = "jack.empty"

    at: JackLocation


@dataclass(frozen=True)
class ClueFound(Event):
    id: ClassVar[str] = "jack.clue"

    at: JackLocation
