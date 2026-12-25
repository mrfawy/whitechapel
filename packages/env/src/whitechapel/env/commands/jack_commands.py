from dataclasses import dataclass
from typing import ClassVar

from whitechapel.env.commands.command import Command
from whitechapel.env.components.graph.jack_location import JackLocation
from whitechapel.env.components.track.move_kind import MoveKind


@dataclass
class JackMove(Command):
    """A move of Jack's pawn to a spot, of its class's kind. Two moves are equal
    only if they are of one class: an alley and a coach leg to one spot differ."""

    to: JackLocation
    kind: ClassVar[MoveKind]


@dataclass
class MoveJackNormal(JackMove):
    """A normal move: to an adjacent circle, not passing a crossing held by police."""

    kind: ClassVar[MoveKind] = MoveKind.normal


@dataclass
class MoveJackAlley(JackMove):
    """Special move: cross a block of houses to another circle on its perimeter."""

    kind: ClassVar[MoveKind] = MoveKind.alley


@dataclass
class MoveJackCoach(JackMove):
    """Special move, one leg of a coach ride (two legs per coach, one turn)."""

    kind: ClassVar[MoveKind] = MoveKind.coach


@dataclass
class DeclareEscape(Command):
    """Jack declares his escape: he just made a normal move onto his hideout (rulebook pp. 16, 18)."""


@dataclass
class SkipDeclare(Command):
    """Jack stays silent on his hideout; his turn ends. Invisible to the police (rulebook pp. 16, 18)."""


@dataclass
class ReportJackMove(Command):
    """A reported Jack (GameMode.reportedJack) made a move of this kind; where
    to stays unknown. A coach is one report for both legs."""

    kind: MoveKind


@dataclass
class ReportJackEscape(Command):
    """A reported Jack made a normal move and declared his escape: the night ends."""


@dataclass
class ReportJackStuck(Command):
    """A reported Jack can't move (the police block every way): Jack loses."""
