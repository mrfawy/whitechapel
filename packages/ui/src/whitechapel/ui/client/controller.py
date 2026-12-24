import time
from collections.abc import Callable

import pygame

from whitechapel.env.commands.command import Command
from whitechapel.env.commands.police_commands import PoliceArrest, PoliceSearch
from whitechapel.env.components.graph.board_location import BoardLocation
from whitechapel.env.rl.side import Side
from whitechapel.play import Seat, Session
from whitechapel.play.labels import describe, spot
from whitechapel.ui import palette
from whitechapel.ui.belief_view import BeliefView
from whitechapel.ui.client.input_stage import InputStage
from whitechapel.ui.client.key_bindings import KeyBindings
from whitechapel.ui.client.panel_line import PanelLine
from whitechapel.ui.client.play_recorder import PlayRecorder
from whitechapel.ui.client.setup_draft import SetupDraft
from whitechapel.ui.client.turn_input import TurnInput


class Controller:
    """What the client's person does to a play session, apart from the window
    (ui/client/client.py): the session, what is being entered (`turn`,
    `draft`), the messages and the answer to tell at the board, and the
    actions the buttons, keys and clicks call. It reads the game through the
    session only.

    One Undo and one Redo serve everything. While a night's setup is being
    clicked in, Undo takes back its last choice (`SetupDraft`); with none made,
    Undo takes back the last move (a night's setup whole) and Redo plays it
    again (`Session.undo`, `redo`), in every mode and once the game is over. A
    watched game pauses when a move is taken back; stepping or resuming plays
    the moves taken back first, then the policies move again. With a
    `recorder`, each game is written as a trace when it ends (PlayRecorder)."""

    def __init__(
        self,
        makeSession: Callable[[], Session],
        keys: KeyBindings,
        *,
        delay: float,
        clock: Callable[[], float] = time.time,
        recorder: PlayRecorder | None = None,
    ):
        self.makeSession, self.keys = makeSession, keys
        self.delay, self.clock = delay, clock  # seconds between a watched game's moves
        self.recorder = recorder  # writes each game that ends as a trace (None: no recording)
        self.beliefView = BeliefView.off  # kept across games
        self.newGame()

    def newGame(self) -> None:
        self.session = self.makeSession()
        self.turn = TurnInput(self.session)
        self.draft: SetupDraft | None = None
        self.messages: list[PanelLine] = []
        self.tell: str | None = None  # what to answer the police at the board, in large
        self.paused = False
        self.nextStep = self.clock() + self.delay

    @property
    def stage(self) -> InputStage:
        """What the person is doing now: the first stage whose test holds."""
        tests: tuple[tuple[InputStage, Callable[[], bool]], ...] = (
            (InputStage.over, lambda: self.session.over),
            (InputStage.setup, lambda: self.draft is not None),
            (InputStage.watching, lambda: self.session.seating.watching),
            (InputStage.awaitingResult, lambda: self.turn.awaitingResult is not None),
            (InputStage.boardCheck, lambda: self.suggestedCheck() is not None),
            (InputStage.choosing, lambda: bool(self.turn.choices)),
        )
        return next((stage for stage, holds in tests if holds()), InputStage.turn)

    # ---------- moves ----------

    def _play(self, command: Command) -> None:
        misfits = self.session.facts.beliefMisfits
        self.tell = None
        errors = self.session.play(command)
        self.messages = [PanelLine(e, palette.ERROR) for e in errors]
        self.turn.reset()
        if errors:
            return
        if not self.session.seating.jackKnown and self.session.facts.beliefMisfits > misfits:
            self.messages = self._misfit(command)
        if self.session.seating.seat(Side.police) == Seat.mirrored:
            self.tell = _answerToTell(self.session, command)

    def choose(self, command: Command) -> None:
        ready = self.turn.choose(command)
        if ready is not None:
            self._play(ready)

    def result(self, *, found: bool) -> None:
        self._play(self.turn.result(found=found))

    def playSuggested(self) -> None:
        tips = self.session.suggestions()
        if tips:
            self.choose(tips[0].command)

    def suggestedCheck(self) -> PoliceSearch | PoliceArrest | None:
        """The top suggestion when it's a search or arrest whose result is told at
        the board: then one key plays it with its result (`playSuggestedCheck`)."""
        if self.session.seating.jackKnown or self.turn.awaitingResult is not None or self.turn.choices:
            return None
        tips = self.session.suggestions()
        command = tips[0].command if tips else None
        return command if isinstance(command, (PoliceSearch, PoliceArrest)) else None

    def playSuggestedCheck(self, *, found: bool) -> None:
        """The suggested search or arrest, played with what the board found."""
        command = self.suggestedCheck()
        if command is not None:
            self.choose(command)  # waits for its result
            self.result(found=found)

    def pick(self, location: BoardLocation) -> None:
        """A left click on the board: a setup's choice, or the turn's target (a search on a spot)."""
        if self.draft is not None:
            self.draft.pick(location)
        elif self._entering():
            self._clicked(self.turn.click(location))

    def arrest(self, location: BoardLocation) -> None:
        """A right click on the board: an arrest on the spot, when one is legal."""
        if self.draft is None and self._entering():
            self._clicked(self.turn.arrest(location))

    def targets(self) -> list[BoardLocation]:
        """The board locations a click can pick now."""
        if self.draft is not None:
            return list(self.draft.candidates())
        return self.turn.targets() if self._entering() else []

    def confirmSetup(self) -> None:
        if self.draft is None:
            return
        errors = self.session.setup(self.draft.toSetup())
        self.messages = [PanelLine(e, palette.ERROR) for e in errors]
        if not errors:
            self.draft = None

    # ---------- undo and redo ----------

    @property
    def canUndo(self) -> bool:
        return self._setupChoices or self.session.canUndo

    @property
    def canRedo(self) -> bool:
        """Not while setup choices are made: playing the move again would drop them."""
        return self.session.canRedo and not self._setupChoices

    def undo(self) -> None:
        if self.draft is not None and self.draft.history:
            self.draft.undo()
            return
        taken = self.session.undo()
        if taken is not None:
            self._rewound(f"Took back: {describe(taken)}")

    def redo(self) -> None:
        if not self.canRedo:
            return
        again = self.session.redo()
        if again is not None:
            self._rewound(f"Played again: {describe(again)}")

    # ---------- watching and the view ----------

    def togglePause(self) -> None:
        self.paused = not self.paused
        self.nextStep = self.clock() + self.delay

    def stepWatch(self) -> None:
        """One move of a watched game: a move taken back first, else the policy's."""
        if self.session.canRedo:
            self.session.redo()
        elif not self.session.over:
            self.session.step()

    def cycleBelief(self) -> None:
        self.beliefView = self.beliefView.next()

    def tick(self) -> None:
        """Each frame: draft the setup the game waits for, step a watched game
        when its move is due, and record a game that has just ended."""
        rules = self.session.setupRules()
        if rules is not None and self.draft is None:
            self.draft = SetupDraft(rules)
        if self.stage == InputStage.watching and not self.paused and self.clock() >= self.nextStep:
            self.stepWatch()
            self.nextStep = self.clock() + self.delay
        recorded = self.recorder.ended(self.session) if self.recorder is not None else None
        if recorded is not None:
            self.messages = [PanelLine(f"Recorded: {recorded}", palette.DIM)]

    # ---------- helpers ----------

    @property
    def _setupChoices(self) -> bool:
        """Whether a setup is being clicked in with a choice made."""
        return self.draft is not None and bool(self.draft.history)

    def _entering(self) -> bool:
        """Whether a click on the board enters a move now (not while watching, or while a result is asked)."""
        return (
            not self.session.seating.watching
            and self.session.sideToMove is not None
            and self.turn.awaitingResult is None
        )

    def _clicked(self, ready: Command | None) -> None:
        if ready is not None:
            self._play(ready)

    def _misfit(self, command: Command) -> list[PanelLine]:
        """An alert, not a refusal: what was entered (with its result) fits no
        route of Jack the police belief knows, so it's likely a mistake; undo
        takes it back."""
        return [
            PanelLine("Doesn't fit any route of Jack:", palette.ERROR),
            PanelLine(f"  {describe(command)}", palette.ERROR),
            PanelLine(f"Undo [{pygame.key.name(self.keys.undo)}] if it was entered wrong", palette.ERROR),
        ]

    def _rewound(self, message: str) -> None:
        """After an undo or redo: what was being entered belonged to the old
        position, and a watched game waits."""
        self.turn.reset()
        self.draft = None  # a setup the game waits for is drafted again (`tick`)
        self.tell = None
        self.messages = [PanelLine(message, palette.DIM)]
        self.paused = self.session.seating.watching


def _answerToTell(session: Session, command: Command) -> str | None:
    """What to tell the mirrored police at the board after their search or arrest, if anything."""
    if isinstance(command, PoliceSearch):
        return f"Tell them: {'a CLUE' if session.answer(command) else 'nothing'} at {spot(command.at)}"
    if isinstance(command, PoliceArrest) and not session.answer(command):
        return f"Tell them: nobody at {spot(command.at)}"
    return None
