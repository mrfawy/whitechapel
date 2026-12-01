"""The info panel to the right of the board: night, phase, active player, log."""

import pygame

from components.track.actor_type import ActorType
from play.event_log import EventLog
from play.labels import officerName
from ui import palette
from ui.assets import font
from ui.geometry import HEIGHT, PANEL, WIDTH
from ui.log_colors import lineColor, readable
from ui.shapes import circleAlpha, legendItem

BG = palette.PANEL_BACKGROUND
TEXT = palette.TEXT
DIM = palette.DIM
JACK = palette.JACK


class UIPanel:
    def __init__(self, screen: pygame.Surface, game, log: EventLog, result: str = ""):
        self.screen, self.game, self.log, self.result = screen, game, log, result
        self.x, self.y = WIDTH + 16, 14

    def line(self, text: str, color=TEXT, size: int = 24, bold: bool = False, dy: int = 0):
        sf = font(size, bold).render(text, True, color)
        self.screen.blit(sf, (self.x, self.y))
        self.y += sf.get_height() + 4 + dy

    def draw(self):
        pygame.draw.rect(self.screen, BG, (WIDTH, 0, PANEL, HEIGHT))
        g, tf = self.game, self.game.trackingFacade
        state = g.fsm.currentState
        night = tf.getNight()

        self.line("Letters from Whitechapel", TEXT, 30, bold=True, dy=6)
        double = "  (double event)" if night == 2 else ""
        self.line(f"Night {night + 1} of 4{double}", TEXT, 28, bold=True)
        self.line(f"Phase: {self.phase(state)}", TEXT)
        self.activeLine()
        self.line(f"Jack: {tf.movesLeft()} moves left, coach {tf.coachLeft()}, alley {tf.alleyLeft()}", JACK)
        pr = tf.publicRecord
        self.line(
            f"Tonight: {len(pr.cluesTonight)} clues, {len(pr.emptyTonight)} empty, "
            f"{len(pr.failedArrestsTonight)} failed arrests",
            DIM,
            dy=6,
        )

        self.legend()
        if self.result:
            self.line(self.result, palette.PROMPT, 28, bold=True, dy=4)
        self.history()

    def phase(self, state) -> str:
        name = type(state).__name__ if state is not None else ""
        if name == "EscapeTheNight":
            if getattr(state, "declarePending", False):
                return "Jack is on his hideout: declare?"
            if getattr(state, "coachStart", None) is not None:
                return "Jack's coach: second leg"
            return "Jack moves"
        if name == "HuntingTheMonster":
            return "Police move"
        if name == "CluesAndSuspicion":
            if getattr(state, "searching", False):
                return "Clues: searching (no arrest now)"
            return "Clues: search or arrest"
        if self.game.fsm.isEndState(state):
            return "Game over"
        return name or "-"

    def activeLine(self):
        a = self.game.trackingFacade.getActiveActor()
        if a is None:
            return
        if a.actorType == ActorType.jack:
            self.line("Active: Jack", JACK, bold=True)
            return
        color = pygame.Color(palette.OFFICER_COLORS[a.actorType])
        sf = font(24, True).render(f"Active: {officerName(a.actorType)}", True, readable(color))
        circleAlpha(self.screen, color, (self.x + 7, self.y + 8), 7)
        self.screen.blit(sf, (self.x + 20, self.y))
        self.y += sf.get_height() + 4

    def legend(self):
        for kind, color, label in palette.LEGEND:
            legendItem(self.screen, kind, color, (self.x + 7, self.y + 8))
            sf = font(20).render(label, True, DIM)
            self.screen.blit(sf, (self.x + 20, self.y))
            self.y += sf.get_height() + 4
        self.y += 6

    def history(self):
        pygame.draw.line(self.screen, DIM, (self.x, self.y), (WIDTH + PANEL - 16, self.y))
        self.y += 6
        rowH = font(20).get_height() + 3
        rows = max(0, (HEIGHT - self.y - 8) // rowH)
        for line in self.log.lines[-rows:] if rows else []:
            sf = font(20).render(line.text, True, lineColor(line))
            self.screen.blit(sf, (self.x, self.y))
            self.y += rowH
