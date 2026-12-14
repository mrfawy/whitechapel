from typing import TYPE_CHECKING

from whitechapel.env.commands.command import Command
from whitechapel.env.commands.jack_commands import (
    DeclareEscape,
    ReportJackEscape,
    ReportJackMove,
    ReportJackStuck,
    SkipDeclare,
)
from whitechapel.env.commands.police_commands import PoliceSearch
from whitechapel.env.components.track.move_track import TIMES_OF_CRIME
from whitechapel.play.labels import describe, spot, timeOfCrime
from whitechapel.ui.client.button import Button
from whitechapel.ui.client.button_icon import ButtonIcon
from whitechapel.ui.client.button_tone import ButtonTone
from whitechapel.ui.client.setup_draft import SetupDraft
from whitechapel.ui.client.setup_step import SetupStep

if TYPE_CHECKING:
    from whitechapel.ui.client.client import Client

REPORT_KINDS = {"normal": 0, "alley": 1, "coach": 2}


def reportOrder(command: Command) -> int:
    """Jack's commands without a target, in the order the panel lists them."""
    if isinstance(command, ReportJackMove):
        return REPORT_KINDS[command.kind.value]
    return {ReportJackEscape: 3, DeclareEscape: 0, SkipDeclare: 1, ReportJackStuck: 9}.get(type(command), 5)


def tone(command: Command, default: Command | None) -> ButtonTone:
    if command == default:
        return ButtonTone.primary
    return ButtonTone.warn if isinstance(command, ReportJackStuck) else ButtonTone.normal


class ActionButtons:
    """The panel's buttons: what the person can do now, each with its key if it
    has one. The client presses a button by click or by key alike, and only
    while it's enabled."""

    def __init__(self, client: "Client"):
        self.client = client

    def buttons(self) -> list[Button]:
        return self.actions() + self.tools()

    def tools(self) -> list[Button]:
        """The buttons always shown, in a row of their own: undo and redo (as icons), the belief overlay."""
        c, keys = self.client, self.client.keys
        return [
            Button("Undo", c.undo, enabled=c.canUndo, key=keys.undo, icon=ButtonIcon.undo),
            Button("Redo", c.redo, enabled=c.canRedo, key=keys.redo, icon=ButtonIcon.redo),
            Button(f"Belief: {c.beliefView.value}", c.cycleBelief, key=keys.belief),
        ]

    def actions(self) -> list[Button]:
        c, keys = self.client, self.client.keys
        if c.session.over:
            return [Button("New game", c.newGame, tone=ButtonTone.primary)]  # undo still steps back into it
        if c.draft is not None:
            return self.setup(c.draft)
        if c.watching:
            return [
                Button("Resume" if c.paused else "Pause", c.togglePause, key=keys.pause),
                Button("Step", c.stepWatch, enabled=c.paused, key=keys.next),  # one move, while paused
            ]
        cancel = Button("Cancel", c.turn.reset, key=keys.cancel)
        if c.turn.awaitingResult is not None:
            search = isinstance(c.turn.awaitingResult, PoliceSearch)
            return [
                Button(
                    "Clue found" if search else "Caught Jack!",
                    lambda: c.result(True),
                    tone=ButtonTone.primary,
                    key=keys.found,
                ),
                Button("Nothing" if search else "Nobody there", lambda: c.result(False), key=keys.nothing),
                cancel,
            ]
        check = c.suggestedCheck()
        if check is not None:  # asked at the board, then answered with one key
            at, search = spot(check.at), isinstance(check, PoliceSearch)
            return [
                Button(
                    f"Clue at {at}" if search else f"Caught Jack at {at}",
                    lambda: c.playSuggestedWith(True),
                    tone=ButtonTone.primary,
                    key=keys.found,
                ),
                Button(
                    f"Nothing at {at}" if search else f"Nobody at {at}",
                    lambda: c.playSuggestedWith(False),
                    tone=ButtonTone.primary,
                    key=keys.nothing,
                ),
            ]
        if c.turn.choices:
            return [
                Button(describe(command), lambda command=command: c.choose(command)) for command in c.turn.choices
            ] + [cancel]
        untargeted = c.turn.untargeted()
        tips = c.session.suggestions()
        suggested = tips[0].command if tips else None
        default = self.default(untargeted, suggested)
        buttons = [
            Button(
                describe(command),
                lambda command=command: c.choose(command),
                tone=tone(command, default),
                key=keys.next if command == default else None,
            )
            for command in sorted(untargeted, key=lambda command: (command != default, reportOrder(command)))
        ]
        if suggested is not None and default is None:  # a move on the board: no button of its own
            buttons.insert(0, Button("Play suggested", c.playSuggested, tone=ButtonTone.primary, key=keys.next))
        return buttons

    def default(self, untargeted: list[Command], suggested: Command | None) -> Command | None:
        """The button that takes the next key: the suggested move when it's one of
        the buttons, else a reported Jack's normal move, the most common report."""
        if suggested is not None:
            return suggested if suggested in untargeted else None
        normal = [
            command for command in untargeted if isinstance(command, ReportJackMove) and command.kind.value == "normal"
        ]
        return normal[0] if normal else None

    def setup(self, draft: SetupDraft) -> list[Button]:
        """The Time of the Crime and the confirmation, once the board's part of the setup is clicked in."""
        if not draft.picksTime:
            return []
        keys = self.client.keys
        times = [
            Button(
                timeOfCrime(time),
                lambda time=time: draft.setTime(time),
                tone=ButtonTone.chosen if draft.timeOfCrime == time else ButtonTone.normal,
                key=key,
            )
            for time, key in zip(TIMES_OF_CRIME, keys.times, strict=True)
        ]
        return times + [
            Button(
                "Confirm setup",
                self.client.confirmSetup,
                tone=ButtonTone.primary,
                enabled=draft.step == SetupStep.confirm,
                key=keys.next,
            ),
        ]
