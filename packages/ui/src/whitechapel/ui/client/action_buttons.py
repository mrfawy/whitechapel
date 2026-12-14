from collections.abc import Callable
from functools import partial

from whitechapel.env.commands.command import Command
from whitechapel.env.commands.jack_commands import (
    DeclareEscape,
    ReportJackEscape,
    ReportJackMove,
    ReportJackStuck,
    SkipDeclare,
)
from whitechapel.env.commands.police_commands import PoliceArrest, PoliceSearch
from whitechapel.env.components.track.move_kind import MoveKind
from whitechapel.env.components.track.move_track import TIMES_OF_CRIME
from whitechapel.play.labels import describe, spot, timeOfCrime
from whitechapel.ui.client.button import Button
from whitechapel.ui.client.button_icon import ButtonIcon
from whitechapel.ui.client.button_tone import ButtonTone
from whitechapel.ui.client.controller import Controller
from whitechapel.ui.client.icon_button import IconButton
from whitechapel.ui.client.input_stage import InputStage
from whitechapel.ui.client.key_bindings import KeyBindings
from whitechapel.ui.client.setup_step import SetupStep

# Jack's commands without a target, in the order the panel lists them (any other last)
UNTARGETED_ORDER: tuple[type[Command], ...] = (
    DeclareEscape,
    SkipDeclare,
    ReportJackMove,
    ReportJackEscape,
    ReportJackStuck,
)
REPORT_ORDER = (MoveKind.normal, MoveKind.alley, MoveKind.coach)  # a reported move's kinds, in order


def listOrder(command: Command) -> tuple[int, int]:
    """Where an untargeted command goes in the panel's list."""
    kind = UNTARGETED_ORDER.index(type(command)) if type(command) in UNTARGETED_ORDER else len(UNTARGETED_ORDER)
    report = REPORT_ORDER.index(command.kind) if isinstance(command, ReportJackMove) else 0
    return kind, report


def tone(command: Command, default: Command | None) -> ButtonTone:
    if command == default:
        return ButtonTone.primary
    return ButtonTone.warn if isinstance(command, ReportJackStuck) else ButtonTone.normal


class ActionButtons:
    """The panel's buttons: what the person can do now (one set per input
    stage), each with its key if it has one. The client presses a button by
    click or by key alike, and only while it's enabled."""

    def __init__(self, controller: Controller, keys: KeyBindings):
        self.controller, self.keys = controller, keys
        self._byStage: dict[InputStage, Callable[[], list[Button]]] = {
            InputStage.over: self._over,
            InputStage.setup: self._setup,
            InputStage.watching: self._watching,
            InputStage.awaitingResult: self._awaitingResult,
            InputStage.boardCheck: self._boardCheck,
            InputStage.choosing: self._choosing,
            InputStage.turn: self._turn,
        }

    def buttons(self) -> list[Button]:
        return self.actions() + self.tools()

    def tools(self) -> list[Button]:
        """The buttons always shown, in a row of their own: undo and redo (as icons), the belief overlay."""
        c, keys = self.controller, self.keys
        return [
            IconButton(ButtonIcon.undo, c.undo, enabled=c.canUndo, key=keys.undo),
            IconButton(ButtonIcon.redo, c.redo, enabled=c.canRedo, key=keys.redo),
            Button(f"Belief: {c.beliefView.value}", c.cycleBelief, key=keys.belief),
        ]

    def actions(self) -> list[Button]:
        return self._byStage[self.controller.stage]()

    def _over(self) -> list[Button]:
        return [Button("New game", self.controller.newGame, tone=ButtonTone.primary)]  # undo still steps back

    def _watching(self) -> list[Button]:
        c = self.controller
        return [
            Button("Resume" if c.paused else "Pause", c.togglePause, key=self.keys.pause),
            Button("Step", c.stepWatch, enabled=c.paused, key=self.keys.next),  # one move, while paused
        ]

    def _awaitingResult(self) -> list[Button]:
        c = self.controller
        search = isinstance(c.turn.awaitingResult, PoliceSearch)
        found, nothing = ("Clue found", "Nothing") if search else ("Caught Jack!", "Nobody there")
        return [
            Button(found, partial(c.result, found=True), tone=ButtonTone.primary, key=self.keys.found),
            Button(nothing, partial(c.result, found=False), key=self.keys.nothing),
            self._cancel(),
        ]

    def _boardCheck(self) -> list[Button]:
        """The suggested search or arrest, asked at the board, then answered with one key."""
        c = self.controller
        check: PoliceSearch | PoliceArrest | None = c.suggestedCheck()
        if check is None:
            return []
        at = spot(check.at)
        found, nothing = (
            (f"Clue at {at}", f"Nothing at {at}")
            if isinstance(check, PoliceSearch)
            else (f"Caught Jack at {at}", f"Nobody at {at}")
        )
        return [
            Button(found, partial(c.playSuggestedCheck, found=True), tone=ButtonTone.primary, key=self.keys.found),
            Button(nothing, partial(c.playSuggestedCheck, found=False), tone=ButtonTone.primary, key=self.keys.nothing),
        ]

    def _choosing(self) -> list[Button]:
        c = self.controller
        return [Button(describe(command), partial(c.choose, command)) for command in c.turn.choices] + [self._cancel()]

    def _turn(self) -> list[Button]:
        c = self.controller
        untargeted = c.turn.untargeted()
        tips = c.session.suggestions()
        suggested = tips[0].command if tips else None
        default = _default(untargeted, suggested)
        buttons = [
            Button(
                describe(command),
                partial(c.choose, command),
                tone=tone(command, default),
                key=self.keys.next if command == default else None,
            )
            for command in sorted(untargeted, key=lambda command: (command != default, listOrder(command)))
        ]
        if suggested is not None and default is None:  # a move on the board: no button of its own
            buttons.insert(0, Button("Play suggested", c.playSuggested, tone=ButtonTone.primary, key=self.keys.next))
        return buttons

    def _setup(self) -> list[Button]:
        """The Time of the Crime and the confirmation, once the board's part of the setup is clicked in."""
        draft = self.controller.draft
        if draft is None or not draft.picksTime:
            return []
        times = [
            Button(
                timeOfCrime(time),
                partial(draft.setTime, time),
                tone=ButtonTone.chosen if draft.timeOfCrime == time else ButtonTone.normal,
                key=key,
            )
            for time, key in zip(TIMES_OF_CRIME, self.keys.times, strict=True)
        ]
        confirm = Button(
            "Confirm setup",
            self.controller.confirmSetup,
            tone=ButtonTone.primary,
            enabled=draft.step == SetupStep.confirm,
            key=self.keys.next,
        )
        return [*times, confirm]

    def _cancel(self) -> Button:
        return Button("Cancel", self.controller.turn.reset, key=self.keys.cancel)


def _default(untargeted: list[Command], suggested: Command | None) -> Command | None:
    """The button that takes the next key: the suggested move when it's one of
    the buttons, else a reported Jack's normal move, the most common report."""
    if suggested is not None:
        return suggested if suggested in untargeted else None
    normal = [c for c in untargeted if isinstance(c, ReportJackMove) and c.kind == MoveKind.normal]
    return normal[0] if normal else None
