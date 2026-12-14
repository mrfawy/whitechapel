from typing import Protocol

from whitechapel.env.commands.police_commands import PoliceArrest, PoliceSearch


class Witness(Protocol):
    """Who knows what a search or an arrest finds (rulebook p. 17): the engine,
    from Jack's trail (EngineWitness), or the board, through the command's own
    result when Jack is reported (ReportedWitness)."""

    def found(self, command: PoliceSearch | PoliceArrest) -> bool | None:
        """Whether the search found a clue, or the arrest caught Jack; None: it can't tell."""
        ...
