"""Commands as JSON, for the web API's `play` event and its `commands` list.

A command is an object naming its class, with its arguments:

    {"command": "MoveJackNormal", "to": "<spot id>"}       also MoveJackAlley, MoveJackCoach
    {"command": "DeclareEscape"}                           also SkipDeclare (Jack on his hideout)
    {"command": "MovePolice", "officer": "Police-1", "to": "<crossing id>"}
    {"command": "PoliceSearch", "officer": "Police-1", "at": "<spot id>"}   also PoliceArrest

These are the moves of a web game: Jack and the police both played at the
client, the setup drawn at random (`Session.hotseat`).
"""

from typing import Any

from whitechapel.env.commands.command import Command
from whitechapel.env.commands.jack_commands import (
    DeclareEscape,
    MoveJackAlley,
    MoveJackCoach,
    MoveJackNormal,
    SkipDeclare,
)
from whitechapel.env.commands.police_commands import MovePolice, PoliceArrest, PoliceSearch
from whitechapel.env.components.graph.graph_facade import GraphFacade
from whitechapel.env.components.track.actor import Actor
from whitechapel.env.components.track.actor_type import OFFICERS, ActorType

JACK_MOVES = {cls.__name__: cls for cls in (MoveJackNormal, MoveJackAlley, MoveJackCoach)}
JACK_CHOICES = {cls.__name__: cls for cls in (DeclareEscape, SkipDeclare)}
POLICE_ACTIONS = {cls.__name__: cls for cls in (PoliceSearch, PoliceArrest)}


def commandAsJson(cmd: Command) -> dict[str, str]:
    """The command as the web API names it."""
    name = type(cmd).__name__
    if isinstance(cmd, MoveJackNormal | MoveJackAlley | MoveJackCoach):
        return {"command": name, "to": cmd.to.id}
    if isinstance(cmd, DeclareEscape | SkipDeclare):
        return {"command": name}
    if isinstance(cmd, MovePolice):
        return {"command": name, "officer": cmd.police.actorType.value, "to": cmd.to.id}
    if isinstance(cmd, PoliceSearch | PoliceArrest):
        return {"command": name, "officer": cmd.police.actorType.value, "at": cmd.at.id}
    raise ValueError(f"not a web game's command: {name}")


def commandFromJson(payload: Any, gf: GraphFacade) -> Command:
    """The command a payload names; ValueError if it names none (whether it is
    legal now is the session's to say)."""
    if not isinstance(payload, dict):
        raise ValueError("a command is an object with a 'command' field")
    name = payload.get("command")
    if name in JACK_MOVES:
        return JACK_MOVES[name](to=gf.spot(_id(payload, "to")))
    if name in JACK_CHOICES:
        return JACK_CHOICES[name]()
    if name == MovePolice.__name__:
        return MovePolice(_officer(payload), to=gf.crossing(_id(payload, "to")))
    if name in POLICE_ACTIONS:
        return POLICE_ACTIONS[name](_officer(payload), at=gf.spot(_id(payload, "at")))
    raise ValueError(f"no such command: {name}")


def _id(payload: dict, field: str) -> str:
    value = payload.get(field)
    if not isinstance(value, str):
        raise ValueError(f"'{field}' names a spot or crossing by its id")
    return value


def _officer(payload: dict) -> Actor:
    officer = payload.get("officer")
    if officer not in {o.value for o in OFFICERS}:
        raise ValueError(f"no such officer: {officer}")
    return Actor(actorType=ActorType(officer))
