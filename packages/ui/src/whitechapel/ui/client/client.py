import time
from collections.abc import Callable

import pygame

from whitechapel.env.commands.command import Command
from whitechapel.env.commands.police_commands import PoliceArrest, PoliceSearch
from whitechapel.env.rl.side import Side
from whitechapel.play import Seat, Session
from whitechapel.play.labels import describe, spot
from whitechapel.ui import palette
from whitechapel.ui.assets import startPygame
from whitechapel.ui.belief_view import BeliefView
from whitechapel.ui.board_view import BoardView
from whitechapel.ui.client.action_buttons import ActionButtons
from whitechapel.ui.client.board_overlay import BoardOverlay
from whitechapel.ui.client.button import Button
from whitechapel.ui.client.client_panel import ClientPanel
from whitechapel.ui.client.key_bindings import KeyBindings
from whitechapel.ui.client.panel_line import PanelLine
from whitechapel.ui.client.picking import nearest
from whitechapel.ui.client.prompts import Prompts
from whitechapel.ui.client.setup_draft import SetupDraft
from whitechapel.ui.client.turn_input import TurnInput
from whitechapel.ui.geometry import HEIGHT, PANEL, WIDTH


class Client:
    """The pygame client (doc/rl-review.md R12) on a play session.

    - watch: two policies play; pause, or step one move at a time.
    - assist the police: the person plays the police at a physical board and
      mirrors Jack's public moves; the police policy suggests moves.
    - assist Jack: the person plays Jack and mirrors the police's moves; the
      Jack policy suggests moves, and the engine says what to answer to searches.
    Each night of an assist mode starts by mirroring the board's setup.

    Click highlighted locations on the board; the panel has everything else
    (`ActionButtons`). A key presses the button that shows it, and only while
    that button is enabled; the keys are the person's (`KeyBindings`,
    ui/client/keys.toml).

    One Undo and one Redo, drawn as the usual curved arrows, serve everything. While a night's setup is being
    clicked in, Undo takes back its last choice (`SetupDraft`); with none
    made, Undo takes back the last move (a night's setup whole) and Redo plays
    it again (`Session.undo`, `redo`), in every mode and once the game is
    over: to correct a move mis-entered from the board, or to step through a
    game.
    A watched game pauses when a move is taken back; stepping or resuming
    plays the moves taken back first, then the policies move again.

    The client keeps what the person is entering (`turn`, `draft`) and the
    messages; it reads the game through the session only. The panel's text is
    `Prompts`', the marks over the board `BoardOverlay`'s.
    """

    def __init__(self, makeSession: Callable[[], Session], title: str, keys: KeyBindings, delay: float = 0.6):
        startPygame()
        self.screen = pygame.display.set_mode(size=(WIDTH + PANEL, HEIGHT))
        pygame.display.set_caption(f"Whitechapel: {title}")
        self.clock = pygame.time.Clock()
        self.board = BoardView(self.screen)
        self.overlay = BoardOverlay(self.screen)
        self.panel = ClientPanel(self.screen)
        self.prompts = Prompts(self)
        self.keys = keys
        self.actionButtons = ActionButtons(self)
        self.makeSession, self.title, self.delay = makeSession, title, delay
        self.beliefView = BeliefView.off  # kept across games
        self.newGame()

    def newGame(self):
        self.session = self.makeSession()
        self.turn = TurnInput(self.session)
        self.draft: SetupDraft | None = None
        self.messages: list[PanelLine] = []
        self.tell: str | None = None  # what to answer the police at the board, in large
        self.paused = False
        self.nextStep = time.time() + self.delay
        self.shown: list[Button] = []  # the buttons last drawn: what a click can hit

    @property
    def watching(self) -> bool:
        return all(seat == Seat.policy for seat in self.session.seats.values())

    # ---------- actions ----------

    def play(self, command: Command):
        misfits = self.session.facts.beliefMisfits
        self.tell = None
        errors = self.session.play(command)
        self.messages = [PanelLine(e, palette.ERROR) for e in errors]
        self.turn.reset()
        if not errors and not self.session.jackKnown and self.session.facts.beliefMisfits > misfits:
            self.messages = self.misfit(command)
        if errors or self.session.seats[Side.police] != Seat.mirrored:
            return
        if isinstance(command, PoliceSearch):
            self.tell = f"Tell them: {'a CLUE' if self.session.answer(command) else 'nothing'} at {spot(command.at)}"
        elif isinstance(command, PoliceArrest) and not self.session.answer(command):
            self.tell = f"Tell them: nobody at {spot(command.at)}"

    def misfit(self, command: Command) -> list[PanelLine]:
        """An alert, not a refusal: what was entered (with its result) fits no
        route of Jack the police belief knows, so it's likely a mistake; undo
        takes it back."""
        return [
            PanelLine("Doesn't fit any route of Jack:", palette.ERROR),
            PanelLine(f"  {describe(command)}", palette.ERROR),
            PanelLine(f"Undo [{pygame.key.name(self.keys.undo)}] if it was entered wrong", palette.ERROR),
        ]

    def choose(self, command: Command):
        ready = self.turn.choose(command)
        if ready is not None:
            self.play(ready)

    def result(self, found: bool):
        self.play(self.turn.result(found))

    def playSuggested(self):
        tips = self.session.suggestions()
        if tips:
            self.choose(tips[0].command)

    def suggestedCheck(self) -> PoliceSearch | PoliceArrest | None:
        """The top suggestion when it's a search or arrest whose result is told at
        the board: then one key plays it with its result (`playSuggestedWith`)."""
        if self.session.jackKnown or self.turn.awaitingResult is not None or self.turn.choices:
            return None
        tips = self.session.suggestions()
        command = tips[0].command if tips else None
        return command if isinstance(command, (PoliceSearch, PoliceArrest)) else None

    def playSuggestedWith(self, found: bool):
        """The suggested search or arrest, played with what the board found."""
        command = self.suggestedCheck()
        if command is not None:
            self.choose(command)  # waits for its result
            self.result(found)

    def confirmSetup(self):
        if self.draft is None:
            return
        errors = self.session.setup(self.draft.toSetup())
        self.messages = [PanelLine(e, palette.ERROR) for e in errors]
        if not errors:
            self.draft = None

    @property
    def setupChoices(self) -> bool:
        """Whether a setup is being clicked in with a choice made."""
        return self.draft is not None and bool(self.draft.history)

    @property
    def canUndo(self) -> bool:
        return self.setupChoices or self.session.canUndo

    @property
    def canRedo(self) -> bool:
        """Not while setup choices are made: playing the move again would drop them."""
        return self.session.canRedo and not self.setupChoices

    def undo(self):
        if self.draft is not None and self.draft.history:
            self.draft.undo()
            return
        taken = self.session.undo()
        if taken is not None:
            self.rewound(f"Took back: {describe(taken)}")

    def redo(self):
        if not self.canRedo:
            return
        again = self.session.redo()
        if again is not None:
            self.rewound(f"Played again: {describe(again)}")

    def rewound(self, message: str):
        """After an undo or redo: what was being entered belonged to the old
        position, and a watched game waits."""
        self.turn.reset()
        self.draft = None  # a setup the game waits for is drafted again (`update`)
        self.tell = None
        self.messages = [PanelLine(message, palette.DIM)]
        self.paused = self.watching

    def togglePause(self):
        self.paused = not self.paused
        self.nextStep = time.time() + self.delay

    def stepWatch(self):
        """One move of a watched game: a move taken back first, else the policy's."""
        if self.session.canRedo:
            self.session.redo()
        elif not self.session.over:
            self.session.step()

    def cycleBelief(self):
        self.beliefView = self.beliefView.next()

    # ---------- events ----------

    def onClick(self, pos, arrest: bool = False):
        """A left click, or a right click (`arrest`): on the board, a right click
        on a spot is an arrest there, a left click a search."""
        for b in self.shown:
            if not arrest and b.hit(pos):
                b.onClick()
                return
        if pos[0] >= WIDTH:
            return
        if self.draft is not None:
            if arrest:
                return
            loc = nearest(pos, self.draft.candidates())
            if loc is not None:
                self.draft.pick(loc)
            return
        if self.watching or self.session.sideToMove is None or self.turn.awaitingResult is not None:
            return
        loc = nearest(pos, self.turn.targets())
        if loc is not None:
            ready = self.turn.click(loc, arrest)
            if ready is not None:
                self.play(ready)

    def onKey(self, key: int):
        """A key presses the button that shows it, if that button is enabled now."""
        for b in self.actionButtons.buttons():
            if b.answers(key):
                b.onClick()
                return

    def update(self):
        s = self.session
        rules = s.setupRules()
        if rules is not None and self.draft is None:
            self.draft = SetupDraft(rules)
        if self.watching and not self.paused and not s.over and time.time() >= self.nextStep:
            self.stepWatch()
            self.nextStep = time.time() + self.delay

    # ---------- drawing ----------

    def draw(self):
        s = self.session
        self.board.draw(s.facts, self.beliefView)
        if self.draft is not None:
            self.overlay.drawDraft(self.draft)
        elif not self.watching and not s.over and self.turn.awaitingResult is None:
            self.overlay.drawTurn(self.turn, s.suggestions())
        self.overlay.drawPending(self.turn)
        actions, tools = self.actionButtons.actions(), self.actionButtons.tools()
        self.shown = actions + tools
        suggestions = [] if self.draft else s.suggestions()
        self.panel.draw(
            self.prompts.header(),
            self.tell,
            (self.prompts.prompt(), self.prompts.hint()),
            suggestions,
            actions,
            tools,
            self.messages,
            s.log,
        )

    # ---------- the loop ----------

    def frame(self) -> bool:
        """One frame: the events, a move if one is due, the drawing. False once the window is closed."""
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                return False
            if event.type == pygame.MOUSEBUTTONDOWN and event.button in (1, 3):  # left, right
                self.onClick(event.pos, arrest=event.button == 3)
            if event.type == pygame.KEYDOWN:
                self.onKey(event.key)
        self.update()
        self.draw()
        pygame.display.update()
        self.clock.tick(30)
        return True

    def run(self):
        """Until the window is closed."""
        while self.frame():
            pass
        pygame.quit()
