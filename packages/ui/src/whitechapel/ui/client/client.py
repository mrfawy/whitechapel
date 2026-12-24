from collections.abc import Callable

import pygame

from whitechapel.play import Session
from whitechapel.ui.assets import startPygame
from whitechapel.ui.board_view import BoardView
from whitechapel.ui.client.action_buttons import ActionButtons
from whitechapel.ui.client.board_overlay import BoardOverlay
from whitechapel.ui.client.button import Button
from whitechapel.ui.client.client_panel import ClientPanel
from whitechapel.ui.client.controller import Controller
from whitechapel.ui.client.input_stage import InputStage
from whitechapel.ui.client.key_bindings import KeyBindings
from whitechapel.ui.client.mouse_button import MouseButton
from whitechapel.ui.client.panel_content import PanelContent
from whitechapel.ui.client.picking import nearest
from whitechapel.ui.client.play_recorder import PlayRecorder
from whitechapel.ui.client.prompts import Prompts
from whitechapel.ui.geometry import HEIGHT, PANEL, WIDTH

FRAMES_PER_SECOND = 30
TURN_MARKS = (InputStage.boardCheck, InputStage.choosing, InputStage.turn)  # the stages that mark targets


class Client:
    """The pygame client (doc/rl-review.md R12) on a play session: the window,
    its events and its drawing; what the person does is the `controller`'s.

    - watch: two policies play; pause, or step one move at a time.
    - assist the police: the person plays the police at a physical board and
      mirrors Jack's public moves; the police policy suggests moves.
    - assist Jack: the person plays Jack and mirrors the police's moves; the
      Jack policy suggests moves, and the engine says what to answer to searches.
    Each night of an assist mode starts by mirroring the board's setup.

    Click highlighted locations on the board (a right click on a spot arrests
    there); the panel has everything else (`ActionButtons`). A key presses the
    button that shows it, and only while that button is enabled; the keys are
    the person's (`KeyBindings`, ui/client/keys.toml). Undo and Redo are drawn
    as the usual curved arrows. The panel's text is `Prompts`', the marks over
    the board `BoardOverlay`'s. With a `recorder`, each game played or
    watched is written as a trace when it ends (PlayRecorder).
    """

    def __init__(
        self,
        makeSession: Callable[[], Session],
        title: str,
        keys: KeyBindings,
        *,
        delay: float,
        recorder: PlayRecorder | None = None,
    ):
        startPygame()
        self.screen = pygame.display.set_mode(size=(WIDTH + PANEL, HEIGHT))
        pygame.display.set_caption(f"Whitechapel: {title}")
        self.clock = pygame.time.Clock()
        self.board = BoardView(self.screen)
        self.overlay = BoardOverlay(self.screen)
        self.panel = ClientPanel(self.screen)
        self.keys = keys
        self.controller = Controller(makeSession, keys, delay=delay, recorder=recorder)
        self.prompts = Prompts(self.controller, title)
        self.actionButtons = ActionButtons(self.controller, keys)
        self.shown: list[Button] = []  # the buttons last drawn: what a click can hit

    # ---------- events ----------

    def onLeftClick(self, pos) -> None:
        """A shown button pressed, or a board location picked."""
        button = next((b for b in self.shown if b.hit(pos)), None)
        if button is not None:
            button.onClick()
        elif (location := self._near(pos)) is not None:
            self.controller.pick(location)

    def onRightClick(self, pos) -> None:
        """An arrest on the spot clicked."""
        location = self._near(pos)
        if location is not None:
            self.controller.arrest(location)

    def onKey(self, key: int) -> None:
        """A key presses the button that shows it, if that button is enabled now."""
        button = next((b for b in self.actionButtons.buttons() if b.answers(key)), None)
        if button is not None:
            button.onClick()

    # ---------- drawing ----------

    def draw(self) -> None:
        c = self.controller
        s = c.session
        self.board.draw(s.facts, c.beliefView)
        if c.draft is not None:
            self.overlay.drawDraft(c.draft)
        elif c.stage in TURN_MARKS:
            self.overlay.drawTurn(c.turn, s.suggestions())
        self.overlay.drawPending(c.turn)
        actions, tools = self.actionButtons.actions(), self.actionButtons.tools()
        self.shown = actions + tools
        self.panel.draw(
            PanelContent(
                header=self.prompts.header(),
                tell=c.tell,
                prompt=self.prompts.prompt(),
                hint=self.prompts.hint(),
                suggestions=[] if c.draft else s.suggestions(),
                actions=actions,
                tools=tools,
                messages=c.messages,
                log=s.log,
            )
        )

    # ---------- the loop ----------

    def frame(self) -> bool:
        """One frame: the events, a move if one is due, the drawing. False once the window is closed."""
        clicks = {MouseButton.left: self.onLeftClick, MouseButton.right: self.onRightClick}
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                return False
            if event.type == pygame.MOUSEBUTTONDOWN and event.button in clicks:
                clicks[MouseButton(event.button)](event.pos)
            if event.type == pygame.KEYDOWN:
                self.onKey(event.key)
        self.controller.tick()
        self.draw()
        pygame.display.update()
        self.clock.tick(FRAMES_PER_SECOND)
        return True

    def run(self) -> None:
        """Until the window is closed."""
        while self.frame():
            pass
        pygame.quit()

    def _near(self, pos):
        """The board location a click on the board means, if any."""
        return nearest(pos, self.controller.targets()) if pos[0] < WIDTH else None
