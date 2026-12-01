import time
from collections.abc import Callable

import pygame

from commands.command import Command
from commands.jack_commands import DeclareEscape, ReportJackEscape, ReportJackMove, ReportJackStuck, SkipDeclare
from commands.police_commands import PoliceArrest, PoliceSearch
from components.track.actor_type import ActorType
from play import Seat, Session, Suggestion
from play.labels import describe, officerName, spot
from rl.side import Side
from ui import palette
from ui.belief_layer import BeliefView, UIBelief
from ui.client.button import Button
from ui.client.client_panel import ClientPanel
from ui.client.picking import nearest
from ui.client.setup_draft import SetupDraft
from ui.client.turn_input import TurnInput
from ui.event_log import EventLog
from ui.jack_layer import UIJack
from ui.marks_layer import UIBoardMarks
from ui.move_track import UIMove
from ui.night_track import UINight
from ui.police_layer import UIPolice
from ui.utils import HEIGHT, PANEL, WIDTH, circleAlpha, font, image, marker, ring, startPygame, xy

JACK = (255, 140, 0)
TEXT = (230, 230, 230)
DIM = (150, 150, 160)
ERROR = (255, 120, 120)
TIMES = ["I", "II", "III", "IV", "V"]


class Client:
    """The pygame client (doc/rl-review.md R12) on a play session.

    - watch: two policies play; pause, or step one move at a time.
    - assist the police: the person plays the police at a physical board and
      mirrors Jack's public moves; the police policy suggests moves.
    - assist Jack: the person plays Jack and mirrors the police's moves; the
      Jack policy suggests moves, and the engine says what to answer to searches.
    Each night of an assist mode starts by mirroring the board's setup.
    Click highlighted locations on the board; the panel has everything else.
    The belief button (b) cycles the police belief overlay: off, Jack's
    location, his hideout. Keys: space plays the suggestion (or steps a
    watched game), u undoes a setup choice, b cycles the belief, Esc cancels.
    """

    def __init__(self, makeSession: Callable[[], Session], title: str, delay: float = 0.6):
        startPygame()
        self.screen = pygame.display.set_mode(size=(WIDTH + PANEL, HEIGHT))
        pygame.display.set_caption(f"Whitechapel: {title}")
        self.clock = pygame.time.Clock()
        self.panel = ClientPanel(self.screen)
        self.makeSession, self.title, self.delay = makeSession, title, delay
        self.newGame()

    def newGame(self):
        self.session = self.makeSession()
        self.log = EventLog(self.session.game)
        self.turn = TurnInput(self.session)
        self.draft: SetupDraft | None = None
        self.messages: list[tuple[str, tuple]] = []
        self.paused = False
        self.nextStep = time.time() + self.delay
        self.tips: list[Suggestion] = []
        self.tipsFor: tuple | None = None
        self.shown: list[Button] = []  # the buttons last drawn: what a click can hit
        self.beliefView = getattr(self, "beliefView", BeliefView.off)  # kept across games

    # ---------- what the person can do now ----------

    @property
    def watching(self) -> bool:
        return all(seat == Seat.policy for seat in self.session.seats.values())

    def prompt(self) -> str:
        s = self.session
        if s.over:
            return {"JACK_WON": "Jack escaped: Jack wins", "JACK_LOST": "Jack is caught: the police win"}[s.status.name]
        if self.draft is not None:
            return f"Night {s.game.trackingFacade.getNight() + 1} setup: {self.draft.prompt()}"
        if self.watching:
            return "Paused" if self.paused else "Watching"
        if self.turn.awaitingResult is not None:
            what = "search" if isinstance(self.turn.awaitingResult, PoliceSearch) else "arrest"
            return f"What did the {what} at {spot(self.turn.awaitingResult.at)} find?"
        if self.turn.choices:
            return "Which move?"
        state = s.game.fsm.currentState
        mirrored = s.seatToMove == Seat.mirrored
        if s.sideToMove == Side.jack:
            if mirrored:
                return "What did Jack do?"
            if getattr(state, "declarePending", False):
                return "On your hideout: declare your escape?"
            if getattr(state, "coachStart", None) is not None:
                return "Coach: click the second leg"
            return "Your move: click a spot"
        officer = officerName(s.actor)
        clues = getattr(state, "id", "") == "CluesAndSuspicion"
        if mirrored:
            return f"Enter {officer}'s {'search or arrest: click the spot' if clues else 'move: click the crossing'}"
        if clues:
            return (
                f"{officer}: click a spot to {'search' if getattr(state, 'searching', False) else 'search or arrest'}"
            )
        return f"{officer}: click a crossing to move to"

    def buttons(self) -> list[Button]:
        return self.actionButtons() + [Button(f"Belief: {self.beliefView.value}", self.cycleBelief, key="b")]

    def cycleBelief(self):
        self.beliefView = self.beliefView.next()

    def actionButtons(self) -> list[Button]:
        s = self.session
        if s.over:
            return [Button("New game", self.newGame, tone="primary")]
        if self.draft is not None:
            times = [
                Button(
                    t,
                    lambda n=i + 1: self.draft.setTime(n),
                    tone="chosen" if self.draft.timeOfCrime == i + 1 else "normal",
                    enabled=self.draft.step in ("time", "confirm"),
                )
                for i, t in enumerate(TIMES)
            ]
            return times + [
                Button("Undo", self.draft.undo, enabled=bool(self.draft.history), key="u"),
                Button("Confirm setup", self.confirmSetup, tone="primary", enabled=self.draft.step == "confirm"),
            ]
        if self.watching:
            return [
                Button("Resume" if self.paused else "Pause", self.togglePause, key="p"),
                Button("Step", self.stepWatch, enabled=self.paused, key="space"),
            ]
        if self.turn.awaitingResult is not None:
            search = isinstance(self.turn.awaitingResult, PoliceSearch)
            return [
                Button("Clue found" if search else "Caught Jack!", lambda: self.result(True), tone="primary"),
                Button("Nothing" if search else "Nobody there", lambda: self.result(False)),
                Button("Cancel", self.turn.reset, key="esc"),
            ]
        if self.turn.choices:
            return [Button(describe(c), lambda c=c: self.choose(c)) for c in self.turn.choices] + [
                Button("Cancel", self.turn.reset, key="esc")
            ]
        buttons = [
            Button(describe(c), lambda c=c: self.choose(c), tone="warn" if isinstance(c, ReportJackStuck) else "normal")
            for c in sorted(self.turn.untargeted(), key=self.reportOrder)
        ]
        if self.suggestions():
            buttons.insert(0, Button("Play suggested", self.playSuggested, tone="primary", key="space"))
        return buttons

    @staticmethod
    def reportOrder(cmd: Command) -> int:
        kinds = {"normal": 0, "alley": 1, "coach": 2}
        if isinstance(cmd, ReportJackMove):
            return kinds[cmd.kind.value]
        return {ReportJackEscape: 3, DeclareEscape: 0, SkipDeclare: 1, ReportJackStuck: 9}.get(type(cmd), 5)

    def suggestions(self) -> list[Suggestion]:
        """The policy's top moves, computed once per decision."""
        s = self.session
        key = (
            len(self.log.lines),
            s.game.trackingFacade.moveTracker.getMovesLeft(),
            s.actor,
            str(type(s.game.fsm.currentState)),
        )
        if key != self.tipsFor:
            self.tipsFor = key
            self.tips = [] if s.inSetup or s.over or self.watching else s.suggest(3)
        return self.tips

    # ---------- actions ----------

    def play(self, cmd: Command):
        errors = self.session.play(cmd)
        self.messages = [(e, ERROR) for e in errors]
        self.turn.reset()
        if not errors and self.session.seats[Side.police] == Seat.mirrored and isinstance(cmd, PoliceSearch):
            found = cmd.at in self.session.game.trackingFacade.publicRecord.cluesTonight
            self.messages = [(f"Tell them: {'a CLUE' if found else 'nothing'} at {spot(cmd.at)}", JACK)]
        if (
            not errors
            and self.session.seats[Side.police] == Seat.mirrored
            and isinstance(cmd, PoliceArrest)
            and not self.session.over
        ):
            self.messages = [(f"Tell them: nobody at {spot(cmd.at)}", JACK)]

    def choose(self, cmd: Command):
        ready = self.turn.choose(cmd)
        if ready is not None:
            self.play(ready)

    def result(self, found: bool):
        self.play(self.turn.result(found))

    def playSuggested(self):
        tips = self.suggestions()
        if tips:
            self.choose(tips[0].command)

    def confirmSetup(self):
        errors = self.session.setup(self.draft.toSetup())
        self.messages = [(e, ERROR) for e in errors]
        if not errors:
            self.draft = None

    def togglePause(self):
        self.paused = not self.paused
        self.nextStep = time.time() + self.delay

    def stepWatch(self):
        if not self.session.over:
            self.session.step()

    # ---------- events ----------

    def onClick(self, pos):
        for b in self.shown:
            if b.hit(pos):
                b.onClick()
                return
        if pos[0] >= WIDTH:
            return
        if self.draft is not None:
            loc = nearest(pos, self.draft.candidates())
            if loc is not None:
                self.draft.pick(loc)
            return
        if self.watching or self.session.sideToMove is None or self.turn.awaitingResult is not None:
            return
        loc = nearest(pos, self.turn.targets())
        if loc is not None:
            ready = self.turn.click(loc)
            if ready is not None:
                self.play(ready)

    def onKey(self, key):
        if key == pygame.K_SPACE:
            self.stepWatch() if self.watching else self.playSuggested()
        elif key == pygame.K_b:
            self.cycleBelief()
        elif key == pygame.K_p and self.watching:
            self.togglePause()
        elif key == pygame.K_u and self.draft is not None:
            self.draft.undo()
        elif key == pygame.K_ESCAPE:
            self.turn.reset()

    def update(self):
        s = self.session
        if s.inSetup and self.draft is None:
            self.draft = SetupDraft(s.setupRules())
        if self.watching and not self.paused and not s.over and time.time() >= self.nextStep:
            s.step()
            self.nextStep = time.time() + self.delay

    # ---------- drawing ----------

    def header(self) -> list[tuple[str, tuple]]:
        s, tf = self.session, self.session.game.trackingFacade
        night = tf.getNight()
        lines = [(self.title, TEXT), (f"Night {night + 1} of 4" + ("  (double event)" if night == 2 else ""), TEXT)]
        if not s.inSetup and not s.over:
            who = "Jack" if s.sideToMove == Side.jack else officerName(s.actor)
            seat = {Seat.policy: "policy", Seat.human: "you", Seat.mirrored: "at the board"}[s.seatToMove]
            lines.append((f"To act: {who} ({seat})", JACK if s.sideToMove == Side.jack else TEXT))
            sm = tf.specialMoveTracker
            lines.append(
                (f"Jack: {tf.moveTracker.getMovesLeft()} moves left, coach {sm.coachLeft}, alley {sm.alleyLeft}", JACK)
            )
        return lines

    def draw(self):
        s, tf = self.session, self.session.game.trackingFacade
        self.screen.fill("black")
        self.screen.blit(image("large_orig.jpg", WIDTH, HEIGHT), (0, 0))
        UIBelief(self.screen, tf.beliefTracker).draw(self.beliefView)
        jack = UIJack(self.screen, tf.jackTracker)
        jack.draw()  # Jack's hideout, when the engine knows it
        UIBoardMarks(self.screen, tf).draw()
        UIPolice(self.screen, tf, s.game.policeColorMap).draw()
        jack.draw_jack()  # only when the engine knows where he is
        UINight(self.screen, tf.nightTracker).draw()
        UIMove(self.screen, tf.moveTracker).draw()
        if self.draft is not None:
            self.drawDraft()
        elif not self.watching and not s.over and self.turn.awaitingResult is None:
            for loc in self.turn.targets():
                ring(self.screen, palette.CLICKABLE, xy(loc), 13)
            self.drawSuggestions()
        if self.turn.awaitingResult is not None:
            ring(self.screen, palette.SUGGESTED, xy(self.turn.awaitingResult.at), 18, width=4)
        self.shown = self.buttons()
        self.panel.draw(
            self.header(), self.prompt(), [] if self.draft else self.suggestions(), self.shown, self.messages, self.log
        )

    def drawSuggestions(self):
        """The suggested targets: a white ring with the rank (1 = best), as listed in the panel."""
        for rank, tip in reversed(list(enumerate(self.suggestions(), start=1))):
            target = TurnInput.target(tip.command)
            if target is None:
                continue
            x, y = xy(target)
            ring(self.screen, palette.SUGGESTED, (x, y), 18 if rank == 1 else 15, width=4 if rank == 1 else 2)
            marker(self.screen, (20, 16, 24), (x + 17, y - 17), 9, outline=palette.OUTLINE_LIGHT)
            num = font(20, True).render(str(rank), True, (255, 255, 255))
            self.screen.blit(num, num.get_rect(center=(x + 17, y - 17)))

    def drawDraft(self):
        d = self.draft
        for loc in d.candidates():
            ring(self.screen, palette.CLICKABLE, xy(loc), 13)
        colors = self.session.game.policeColorMap
        officers = [ActorType.police_1, ActorType.police_2, ActorType.police_3, ActorType.police_4, ActorType.police_5]
        for officer, loc in zip(officers, d.officers, strict=False):
            color = pygame.Color(colors[officer])
            circleAlpha(self.screen, (color.r, color.g, color.b, 230), xy(loc), 12)
            num = font(20, True).render(officer.value.split("-")[-1], True, (255, 255, 255))
            self.screen.blit(num, num.get_rect(center=xy(loc)))
        for loc in d.murders:
            marker(self.screen, palette.CRIME, xy(loc), 11, outline=palette.OUTLINE_LIGHT)
        if d.hideout is not None:
            marker(self.screen, palette.HIDEOUT, xy(d.hideout), 11, outline=palette.OUTLINE_LIGHT)

    # ---------- the loop ----------

    def frame(self):
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                return False
            if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                self.onClick(event.pos)
            if event.type == pygame.KEYDOWN:
                self.onKey(event.key)
        self.update()
        self.draw()
        pygame.display.update()
        self.clock.tick(30)
        return True

    def run(self):
        while self.frame():
            pass
        pygame.quit()
