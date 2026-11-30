from typing import Dict, List, Optional

from commands.Command import Command
from commands.PoliceCommands import PoliceArrest, PoliceSearch
from play import Session


class TurnInput:
    """Turns the session's legal commands into what the client offers: board
    targets to click (a crossing to move to, a spot to search, arrest or move
    to) and the commands without a target (Jack's reports, declaring). A target
    that allows several commands asks which (`choices`); a search or arrest
    against a mirrored Jack asks for its result (`awaitingResult`)."""

    def __init__(self, session: Session):
        self.session = session
        self.choices: List[Command] = []  # the commands of a clicked target, to pick from
        self.awaitingResult: Optional[Command] = None  # a search/arrest waiting for its result

    def reset(self):
        self.choices, self.awaitingResult = [], None

    @staticmethod
    def target(cmd: Command):
        return getattr(cmd, "to", None) or getattr(cmd, "at", None)

    def byTarget(self) -> Dict[str, List[Command]]:
        targets: Dict[str, List[Command]] = {}
        for cmd in self.session.options():
            loc = self.target(cmd)
            if loc is not None:
                targets.setdefault(loc.id, []).append(cmd)
        return targets

    def targets(self) -> List:
        """The board locations that have a legal command now."""
        return [self.target(cmds[0]) for cmds in self.byTarget().values()]

    def untargeted(self) -> List[Command]:
        return [c for c in self.session.options() if self.target(c) is None]

    def click(self, loc) -> Optional[Command]:
        """A clicked target: its command, or None (then `choices` holds several)."""
        cmds = self.byTarget().get(loc.id, [])
        if len(cmds) == 1:
            return self.choose(cmds[0])
        self.choices = cmds
        return None

    def choose(self, cmd: Command) -> Optional[Command]:
        """A command to play, or None while its result is still needed."""
        self.choices = []
        if not self.session.jackKnown and isinstance(cmd, (PoliceSearch, PoliceArrest)):
            self.awaitingResult = cmd
            return None
        return cmd

    def result(self, found: bool) -> Command:
        """The pending search's or arrest's result, as told at the board."""
        cmd, self.awaitingResult = self.awaitingResult, None
        if isinstance(cmd, PoliceSearch):
            cmd.clue = found
        else:
            cmd.arrested = found
        return cmd
