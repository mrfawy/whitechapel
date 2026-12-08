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
    def target(cmd: Command) -> BoardLocation | None:
        """Where on the board a command is played: where it goes, or the spot it names."""
        return getattr(cmd, "to", None) or getattr(cmd, "at", None)

    def byTarget(self) -> dict[str, list[Command]]:
        targets: dict[str, list[Command]] = {}
        for cmd in self.session.options():
            loc = self.target(cmd)
            if loc is not None:
                targets.setdefault(loc.id, []).append(cmd)
        return targets

    def targets(self) -> list[BoardLocation]:
        """The board locations that have a legal command now."""
        return [loc for cmds in self.byTarget().values() if (loc := self.target(cmds[0])) is not None]

    def untargeted(self) -> list[Command]:
        return [c for c in self.session.options() if self.target(c) is None]

    def click(self, loc: BoardLocation, arrest: bool = False) -> Command | None:
        """A clicked target: its command, or None (then `choices` holds several,
        or there's none). A right click (`arrest`) only arrests."""
        cmds = self.byTarget().get(loc.id, [])
        if arrest or any(isinstance(cmd, PoliceArrest) for cmd in cmds):
            cmds = [cmd for cmd in cmds if isinstance(cmd, PoliceArrest if arrest else PoliceSearch)]
        if len(cmds) == 1:
            return self.choose(cmds[0])
        self.choices = cmds
        return None

    def canArrest(self) -> bool:
        return any(isinstance(cmd, PoliceArrest) for cmd in self.session.options())

    def choose(self, cmd: Command) -> Command | None:
        """A command to play, or None while its result is still needed."""
        self.choices = []
        if not self.session.jackKnown and isinstance(cmd, (PoliceSearch, PoliceArrest)):
            self.awaitingResult = cmd
            return None
        return cmd

    def result(self, found: bool) -> PoliceSearch | PoliceArrest:
        """The pending search's or arrest's result, as told at the board."""
        cmd, self.awaitingResult = self.awaitingResult, None
        if cmd is None:
            raise ValueError("no search or arrest waits for its result")
        if isinstance(cmd, PoliceSearch):
            cmd.clue = found
        else:
            cmd.arrested = found
        return cmd
