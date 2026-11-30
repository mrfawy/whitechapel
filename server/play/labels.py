"""Short labels for commands, for people (clients, suggestions, logs)."""

from commands.Command import Command
from commands.GameCommands import NightSetup
from commands.JackCommands import (DeclareEscape, MoveJackAlley, MoveJackCoach, MoveJackNormal, ReportJackEscape,
                                   ReportJackMove, ReportJackStuck, SkipDeclare)
from commands.PoliceCommands import MovePolice, PoliceArrest, PoliceSearch


def officerName(actorType) -> str:
    return "Officer " + actorType.name.rsplit("_", 1)[-1]  # police_4 -> Officer 4


def describe(cmd: Command) -> str:
    if isinstance(cmd, MovePolice):
        return f"{officerName(cmd.police.actorType)} to {cmd.to.id}"
    if isinstance(cmd, PoliceSearch):
        result = "" if cmd.clue is None else (": clue" if cmd.clue else ": nothing")
        return f"{officerName(cmd.police.actorType)} searches {cmd.at.id}{result}"
    if isinstance(cmd, PoliceArrest):
        result = "" if cmd.arrested is None else (": arrested!" if cmd.arrested else ": nobody")
        return f"{officerName(cmd.police.actorType)} arrests at {cmd.at.id}{result}"
    if isinstance(cmd, MoveJackNormal):
        return f"Jack moves to {cmd.to.id}"
    if isinstance(cmd, MoveJackAlley):
        return f"Jack takes an alley to {cmd.to.id}"
    if isinstance(cmd, MoveJackCoach):
        return f"Jack's coach to {cmd.to.id}"
    if isinstance(cmd, DeclareEscape):
        return "Jack declares his escape"
    if isinstance(cmd, SkipDeclare):
        return "Jack stays silent"
    if isinstance(cmd, ReportJackMove):
        return {"normal": "Jack made a normal move", "alley": "Jack took an alley",
                "coach": "Jack took a coach"}[cmd.kind.value]
    if isinstance(cmd, ReportJackEscape):
        return "Jack moved and declared his escape"
    if isinstance(cmd, ReportJackStuck):
        return "Jack can't move"
    if isinstance(cmd, NightSetup):
        return (f"setup: officers on {', '.join(c.id for c in cmd.police)}; murder at "
                f"{', '.join(s.id for s in cmd.murders)}; Time of the Crime {'I II III IV V'.split()[cmd.timeOfCrime - 1]}")
    return type(cmd).__name__
