from dataclasses import dataclass

from whitechapel.env.commands.command import Command
from whitechapel.env.components.graph.jack_location import JackLocation
from whitechapel.env.components.track.move_kind import MoveKind


@dataclass
class MoveJackNormal(Command):
    to: JackLocation


@dataclass
class MoveJackAlley(Command):
    """Special move: cross a block of houses to another circle on its perimeter."""

    to: JackLocation


@dataclass
class MoveJackCoach(Command):
    """Special move, one leg of a coach ride (two legs per coach, one turn)."""

    to: JackLocation


@dataclass
class DeclareEscape(Command):
    """Jack declares his escape: he just made a normal move onto his hideout (G6)."""


@dataclass
class SkipDeclare(Command):
    """Jack stays silent on his hideout; his turn ends. Invisible to the police (G6)."""


@dataclass
class ReportJackMove(Command):
    """A reported Jack (GameOptions.jackReported) made a move of this kind; where
    to stays unknown. A coach is one report for both legs."""

    kind: MoveKind


@dataclass
class ReportJackEscape(Command):
    """A reported Jack made a normal move and declared his escape: the night ends."""


@dataclass
class ReportJackStuck(Command):
    """A reported Jack can't move (the police block every way): Jack loses."""
