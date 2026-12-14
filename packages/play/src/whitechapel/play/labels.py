"""Short labels for commands, for people (clients, suggestions, logs).

Spots are named by their number on the printed board (1-195, their `label`).
Crossings have no number: they're picked and shown on the board, never named.
Internal ids (n254) never show."""

from functools import singledispatch

from whitechapel.env.commands.command import Command
from whitechapel.env.commands.game_commands import NightSetup
from whitechapel.env.commands.jack_commands import (
    DeclareEscape,
    MoveJackAlley,
    MoveJackCoach,
    MoveJackNormal,
    ReportJackEscape,
    ReportJackMove,
    ReportJackStuck,
    SkipDeclare,
)
from whitechapel.env.commands.police_commands import MovePolice, PoliceArrest, PoliceSearch
from whitechapel.env.components.graph.jack_location import JackLocation
from whitechapel.env.components.track.actor_type import ActorType
from whitechapel.env.components.track.move_kind import MoveKind
from whitechapel.env.rl.outcome import Outcome


def spot(loc: JackLocation) -> str:
    """A spot by its number on the printed board (1-195)."""
    return f"spot {loc.label}"


def officerName(officer: ActorType) -> str:
    """An officer for people (Police-4 -> Officer 4)."""
    return f"Officer {officer.number}"


def timeOfCrime(time: int) -> str:
    """A Time of the Crime (1 to 5) as on the move track: I to V."""
    return ("I", "II", "III", "IV", "V")[time - 1]


@singledispatch
def describe(command: Command) -> str:
    """A command for people; one function per kind of command below."""
    return type(command).__name__


@describe.register
def _(command: MovePolice) -> str:
    return f"{officerName(command.police.actorType)} moves"  # crossings are shown on the board


@describe.register
def _(command: PoliceSearch) -> str:
    return f"{officerName(command.police.actorType)} searches {spot(command.at)}{_result(command.clue, SEARCHED)}"


@describe.register
def _(command: PoliceArrest) -> str:
    return f"{officerName(command.police.actorType)} arrests at {spot(command.at)}{_result(command.arrested, ARRESTED)}"


@describe.register
def _(command: MoveJackNormal) -> str:
    return f"Jack moves to {spot(command.to)}"


@describe.register
def _(command: MoveJackAlley) -> str:
    return f"Jack takes an alley to {spot(command.to)}"


@describe.register
def _(command: MoveJackCoach) -> str:
    return f"Jack's coach to {spot(command.to)}"


@describe.register
def _(command: DeclareEscape) -> str:
    return "Jack declares his escape"


@describe.register
def _(command: SkipDeclare) -> str:
    return "Jack stays silent"


@describe.register
def _(command: ReportJackMove) -> str:
    return REPORTED_MOVES[command.kind]


@describe.register
def _(command: ReportJackEscape) -> str:
    return "Jack moved and declared his escape"


@describe.register
def _(command: ReportJackStuck) -> str:
    return "Jack can't move"


@describe.register
def _(command: NightSetup) -> str:
    return (
        f"setup: murder at {', '.join(spot(s) for s in command.murders)}; "
        f"Time of the Crime {timeOfCrime(command.timeOfCrime)}"
    )


SEARCHED = {True: ": clue", False: ": nothing"}  # a search's result, once known
ARRESTED = {True: ": arrested!", False: ": nobody"}  # an arrest's
REPORTED_MOVES = {
    MoveKind.normal: "Jack made a normal move",
    MoveKind.alley: "Jack took an alley",
    MoveKind.coach: "Jack took a coach",
}


def _result(result: bool | None, labels: dict[bool, str]) -> str:
    """A search's or arrest's result; nothing while it isn't known (a mirrored Jack's, before it is entered)."""
    return "" if result is None else labels[result]


OUTCOME_LABELS = {
    Outcome.JACK_ESCAPED: "Jack escaped: Jack wins",
    Outcome.JACK_ESCAPED_NIGHT: "Jack got home: Jack wins the night",
    Outcome.JACK_ARRESTED: "Jack is caught: the police win",
    Outcome.JACK_OUT_OF_MOVES: "Jack is out of moves: the police win",
}


def outcomeLabel(outcome: Outcome) -> str:
    """How a game ended, and who won."""
    return OUTCOME_LABELS[outcome]
