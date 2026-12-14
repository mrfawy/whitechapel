"""Short labels for commands, for people (clients, suggestions, logs).

Spots are named by their number on the printed board (1-195, their `label`).
Crossings have no number: they're picked and shown on the board, never named.
Internal ids (n254) never show."""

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
from whitechapel.env.rl.outcome import Outcome


def spot(loc: JackLocation) -> str:
    """A spot by its number on the printed board (1-195)."""
    return f"spot {loc.label}"


def officerNumber(officer: ActorType) -> str:
    """An officer's number, as on the board (Police-4 -> 4)."""
    return officer.value.rsplit("-", 1)[-1]


def officerName(officer: ActorType) -> str:
    """An officer for people (Police-4 -> Officer 4)."""
    return f"Officer {officerNumber(officer)}"


def timeOfCrime(time: int) -> str:
    """A Time of the Crime (1 to 5) as on the move track: I to V."""
    return ("I", "II", "III", "IV", "V")[time - 1]


def describe(command: Command) -> str:
    if isinstance(command, MovePolice):
        return f"{officerName(command.police.actorType)} moves"  # crossings are shown on the board
    if isinstance(command, PoliceSearch):
        result = "" if command.clue is None else (": clue" if command.clue else ": nothing")
        return f"{officerName(command.police.actorType)} searches {spot(command.at)}{result}"
    if isinstance(command, PoliceArrest):
        result = "" if command.arrested is None else (": arrested!" if command.arrested else ": nobody")
        return f"{officerName(command.police.actorType)} arrests at {spot(command.at)}{result}"
    if isinstance(command, MoveJackNormal):
        return f"Jack moves to {spot(command.to)}"
    if isinstance(command, MoveJackAlley):
        return f"Jack takes an alley to {spot(command.to)}"
    if isinstance(command, MoveJackCoach):
        return f"Jack's coach to {spot(command.to)}"
    if isinstance(command, DeclareEscape):
        return "Jack declares his escape"
    if isinstance(command, SkipDeclare):
        return "Jack stays silent"
    if isinstance(command, ReportJackMove):
        return {"normal": "Jack made a normal move", "alley": "Jack took an alley", "coach": "Jack took a coach"}[
            command.kind.value
        ]
    if isinstance(command, ReportJackEscape):
        return "Jack moved and declared his escape"
    if isinstance(command, ReportJackStuck):
        return "Jack can't move"
    if isinstance(command, NightSetup):
        return (
            f"setup: murder at {', '.join(spot(s) for s in command.murders)}; "
            f"Time of the Crime {timeOfCrime(command.timeOfCrime)}"
        )
    return type(command).__name__


OUTCOMES = {
    Outcome.JACK_ESCAPED: "Jack escaped: Jack wins",
    Outcome.JACK_ESCAPED_NIGHT: "Jack got home: Jack wins the night",
    Outcome.JACK_ARRESTED: "Jack is caught: the police win",
    Outcome.JACK_OUT_OF_MOVES: "Jack is out of moves: the police win",
}


def outcomeLabel(outcome: Outcome) -> str:
    """How a game ended, and who won."""
    return OUTCOMES[outcome]
