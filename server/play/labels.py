"""Short labels for commands, for people (clients, suggestions, logs).

Spots are named by their number on the printed board (1-195, their `label`).
Crossings have no number: they're picked and shown on the board, never named.
Internal ids (n254) never show."""

from commands.command import Command
from commands.game_commands import NightSetup
from commands.jack_commands import (
    DeclareEscape,
    MoveJackAlley,
    MoveJackCoach,
    MoveJackNormal,
    ReportJackEscape,
    ReportJackMove,
    ReportJackStuck,
    SkipDeclare,
)
from commands.police_commands import MovePolice, PoliceArrest, PoliceSearch
from components.graph.jack_location import JackLocation
from components.track.actor_type import ActorType
from rl.outcome import Outcome
from rl.policies import Policy
from training.metric import Metric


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


def describe(cmd: Command) -> str:
    if isinstance(cmd, MovePolice):
        return f"{officerName(cmd.police.actorType)} moves"  # crossings are shown on the board
    if isinstance(cmd, PoliceSearch):
        result = "" if cmd.clue is None else (": clue" if cmd.clue else ": nothing")
        return f"{officerName(cmd.police.actorType)} searches {spot(cmd.at)}{result}"
    if isinstance(cmd, PoliceArrest):
        result = "" if cmd.arrested is None else (": arrested!" if cmd.arrested else ": nobody")
        return f"{officerName(cmd.police.actorType)} arrests at {spot(cmd.at)}{result}"
    if isinstance(cmd, MoveJackNormal):
        return f"Jack moves to {spot(cmd.to)}"
    if isinstance(cmd, MoveJackAlley):
        return f"Jack takes an alley to {spot(cmd.to)}"
    if isinstance(cmd, MoveJackCoach):
        return f"Jack's coach to {spot(cmd.to)}"
    if isinstance(cmd, DeclareEscape):
        return "Jack declares his escape"
    if isinstance(cmd, SkipDeclare):
        return "Jack stays silent"
    if isinstance(cmd, ReportJackMove):
        return {"normal": "Jack made a normal move", "alley": "Jack took an alley", "coach": "Jack took a coach"}[
            cmd.kind.value
        ]
    if isinstance(cmd, ReportJackEscape):
        return "Jack moved and declared his escape"
    if isinstance(cmd, ReportJackStuck):
        return "Jack can't move"
    if isinstance(cmd, NightSetup):
        return (
            f"setup: murder at {', '.join(spot(s) for s in cmd.murders)}; "
            f"Time of the Crime {timeOfCrime(cmd.timeOfCrime)}"
        )
    return type(cmd).__name__


OUTCOMES = {
    Outcome.JACK_ESCAPED: "Jack escaped: Jack wins",
    Outcome.JACK_ESCAPED_NIGHT: "Jack got home: Jack wins the night",
    Outcome.JACK_ARRESTED: "Jack is caught: the police win",
    Outcome.JACK_OUT_OF_MOVES: "Jack is out of moves: the police win",
}


def outcomeLabel(outcome: Outcome) -> str:
    """How a game ended, and who won."""
    return OUTCOMES[outcome]


def policyLabel(policy: Policy) -> str:
    """A policy's name; a trained one's also its run and the rate it was saved at."""
    meta = getattr(policy, "meta", None)
    if not meta:
        return policy.name
    metric = Metric(meta.get("metric", Metric.win.value))
    return f"{policy.name} (run {meta.get('run')}, {metric.value} rate {meta.get(metric.rateKey, 0):.0%})"
