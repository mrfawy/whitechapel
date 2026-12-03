from typing import TYPE_CHECKING

from commands.command import Command
from commands.jack_commands import DeclareEscape, ReportJackEscape, ReportJackMove, ReportJackStuck, SkipDeclare
from commands.police_commands import PoliceSearch
from components.track.move_track import TIMES_OF_CRIME
from play.labels import describe, spot, timeOfCrime
from ui.client.button import Button
from ui.client.button_icon import ButtonIcon
from ui.client.button_tone import ButtonTone
from ui.client.setup_draft import SetupDraft
from ui.client.setup_step import SetupStep

if TYPE_CHECKING:
    from ui.client.client import Client

REPORT_KINDS = {"normal": 0, "alley": 1, "coach": 2}


def reportOrder(cmd: Command) -> int:
    """Jack's commands without a target, in the order the panel lists them."""
    if isinstance(cmd, ReportJackMove):
        return REPORT_KINDS[cmd.kind.value]
    return {ReportJackEscape: 3, DeclareEscape: 0, SkipDeclare: 1, ReportJackStuck: 9}.get(type(cmd), 5)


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
            return [Button(describe(cmd), lambda cmd=cmd: c.choose(cmd)) for cmd in c.turn.choices] + [cancel]
        buttons = [
            Button(
                describe(cmd),
                lambda cmd=cmd: c.choose(cmd),
                tone=ButtonTone.warn if isinstance(cmd, ReportJackStuck) else ButtonTone.normal,
            )
            for cmd in sorted(c.turn.untargeted(), key=reportOrder)
        ]
        if c.session.suggestions():
            buttons.insert(0, Button("Play suggested", c.playSuggested, tone=ButtonTone.primary, key=keys.next))
        return buttons

    def setup(self, draft: SetupDraft) -> list[Button]:
        times = [
            Button(
                timeOfCrime(time),
                lambda time=time: draft.setTime(time),
                tone=ButtonTone.chosen if draft.timeOfCrime == time else ButtonTone.normal,
                enabled=draft.picksTime,
            )
            for time in TIMES_OF_CRIME
        ]
        return times + [
            Button(
                "Confirm setup",
                self.client.confirmSetup,
                tone=ButtonTone.primary,
                enabled=draft.step == SetupStep.confirm,
            ),
        ]
