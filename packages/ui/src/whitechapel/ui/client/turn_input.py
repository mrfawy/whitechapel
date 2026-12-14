from whitechapel.env.commands.command import Command
from whitechapel.env.commands.police_commands import PoliceArrest, PoliceSearch
from whitechapel.env.components.graph.board_location import BoardLocation
from whitechapel.play import Session


class TurnInput:
    """Turns the session's legal commands into what the client offers: board
    targets to click (a crossing to move to, a spot to search, arrest or move
    to) and the commands without a target (Jack's reports, declaring). A target
    that allows several commands asks which (`choices`), except a spot to
    search or arrest: a left click searches, a right click arrests. A search or
    arrest against a mirrored Jack asks for its result (`awaitingResult`)."""

    def __init__(self, session: Session):
        self.session = session
        self.choices: list[Command] = []  # the commands of a clicked target, to pick from
        self.awaitingResult: PoliceSearch | PoliceArrest | None = None  # a search/arrest waiting for its result

    def reset(self):
        self.choices, self.awaitingResult = [], None

    @staticmethod
    def target(command: Command) -> BoardLocation | None:
        """Where on the board a command is played: where it goes, or the spot it names."""
        return getattr(command, "to", None) or getattr(command, "at", None)

    def byTarget(self) -> dict[str, list[Command]]:
        targets: dict[str, list[Command]] = {}
        for command in self.session.options():
            loc = self.target(command)
            if loc is not None:
                targets.setdefault(loc.id, []).append(command)
        return targets

    def targets(self) -> list[BoardLocation]:
        """The board locations that have a legal command now."""
        return [loc for commands in self.byTarget().values() if (loc := self.target(commands[0])) is not None]

    def untargeted(self) -> list[Command]:
        return [c for c in self.session.options() if self.target(c) is None]

    def click(self, loc: BoardLocation, arrest: bool = False) -> Command | None:
        """A clicked target: its command, or None (then `choices` holds several,
        or there's none). A right click (`arrest`) only arrests."""
        commands = self.byTarget().get(loc.id, [])
        if arrest or any(isinstance(command, PoliceArrest) for command in commands):
            commands = [
                command for command in commands if isinstance(command, PoliceArrest if arrest else PoliceSearch)
            ]
        if len(commands) == 1:
            return self.choose(commands[0])
        self.choices = commands
        return None

    def canArrest(self) -> bool:
        return any(isinstance(command, PoliceArrest) for command in self.session.options())

    def choose(self, command: Command) -> Command | None:
        """A command to play, or None while its result is still needed."""
        self.choices = []
        if not self.session.seating.jackKnown and isinstance(command, (PoliceSearch, PoliceArrest)):
            self.awaitingResult = command
            return None
        return command

    def result(self, found: bool) -> PoliceSearch | PoliceArrest:
        """The pending search's or arrest's result, as told at the board."""
        command, self.awaitingResult = self.awaitingResult, None
        if command is None:
            raise ValueError("no search or arrest waits for its result")
        if isinstance(command, PoliceSearch):
            command.clue = found
        else:
            command.arrested = found
        return command
