from whitechapel.env.commands.police_commands import PoliceArrest, PoliceSearch


class ReportedWitness:
    """A Witness for a reported Jack (GameMode.reportedJack): the engine doesn't
    know his trail, so each search and arrest carries its result, as told at the
    board (`PoliceSearch.clue`, `PoliceArrest.arrested`); None if it doesn't."""

    def found(self, command: PoliceSearch | PoliceArrest) -> bool | None:
        return command.arrested if isinstance(command, PoliceArrest) else command.clue
