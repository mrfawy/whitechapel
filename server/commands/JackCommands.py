from typing import List, Optional
from pydantic import BaseModel

from commands.Command import Command
from components.graph.JackLocation import JackLocation
from events.JackEvent import MoveKind


class PlaceJack(Command):
    def __init__(self, loc: JackLocation):
        super(Command, self).__init__()
        self.at = loc


class MoveJackMask:
    def __init__(self, to: List[JackLocation]):
        super(MoveJackMask, self).__init__()
        self.to = to


class MoveJackNormal(Command):
    def __init__(self, to: JackLocation):
        super(Command, self).__init__()
        self.to = to


class MoveJackAlley(Command):
    """Special move: cross a block of houses to another circle on its perimeter."""

    def __init__(self, to: JackLocation):
        super(Command, self).__init__()
        self.to = to


class MoveJackCoach(Command):
    """Special move, one leg of a coach ride (two legs per coach, one turn)."""

    def __init__(self, to: JackLocation):
        super(Command, self).__init__()
        self.to = to


class DeclareEscape(Command):
    """Jack declares his escape: he just made a normal move onto his hideout (G6)."""


class SkipDeclare(Command):
    """Jack stays silent on his hideout; his turn ends. Invisible to the police (G6)."""


class ReportJackMove(Command):
    """A reported Jack (GameOptions.jackReported) made a move of this kind; where
    to stays unknown. A coach is one report for both legs."""

    def __init__(self, kind: MoveKind):
        super(Command, self).__init__()
        self.kind = kind


class ReportJackEscape(Command):
    """A reported Jack made a normal move and declared his escape: the night ends."""


class ReportJackStuck(Command):
    """A reported Jack can't move (the police block every way): Jack loses."""
