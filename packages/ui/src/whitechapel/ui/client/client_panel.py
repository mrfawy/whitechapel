from collections.abc import Sequence

import pygame

from whitechapel.play import Suggestion
from whitechapel.play.event_log import EventLog
from whitechapel.ui import palette
from whitechapel.ui.assets import font
from whitechapel.ui.client.button import Button
from whitechapel.ui.client.button_tone import ButtonTone
from whitechapel.ui.client.panel_line import Color, PanelLine
from whitechapel.ui.geometry import HEIGHT, PANEL, WIDTH
from whitechapel.ui.log_colors import lineColor
from whitechapel.ui.shapes import legendItem

BUTTON_H = 34


class ClientPanel:
    """The panel right of the board: where the game is, what to do now, the
    policy's suggestions, the buttons (the moves, then a row of tools), messages,
    and the running log."""

    def __init__(self, screen: pygame.Surface):
        self.screen = screen
        self.x = WIDTH + 14
        self.w = PANEL - 28

    def text(self, y: int, text: str, color: Color = palette.TEXT, size: int = 22, bold: bool = False) -> int:
        sf = font(size, bold).render(text, True, color)
        self.screen.blit(sf, (self.x, y))
        return y + sf.get_height() + 4

    def draw(
        self,
        header: Sequence[PanelLine],
        tell: str | None,
        prompt: tuple[str, str | None],
        suggestions: list[Suggestion],
        buttons: list[Button],
        tools: list[Button],
        messages: Sequence[PanelLine],
        log: EventLog,
    ):
        pygame.draw.rect(self.screen, palette.PANEL_BACKGROUND, (WIDTH, 0, PANEL, HEIGHT))
        y = 12
        for i, line in enumerate(header):  # the first line is the title
            y = self.text(y, line.text, line.color, 28 if i == 0 else 22, bold=i == 0)
        y += 6
        if tell is not None:
            y = self.banner(y, tell)
        text, hint = prompt
        y = self.text(y, text, palette.PROMPT, 24, bold=True)
        if hint is not None:
            y = self.text(y, hint, palette.DIM, 20)
        if suggestions:
            y = self.text(y, "Suggested:", palette.DIM, 20)
            for rank, s in enumerate(suggestions, start=1):  # the rank is on the board too
                odds = f"{s.probability:4.0%}  " if s.probability is not None else ""
                y = self.text(y, f"  {rank}.  {odds}{s.label}", palette.TEXT, 20)
        y += 4
        y = self.layout(buttons, y)
        y = self.toolRow(tools, y + 6)
        for line in messages:
            y = self.text(y, line.text, line.color, 20)
        y = self.legend(y + 4)
        self.history(y + 4, log)

    def banner(self, y: int, text: str) -> int:
        """What to answer the police at the board: the one line that can't be missed."""
        sf = font(28, True).render(text, True, palette.WHITE)
        box = pygame.Rect(self.x, y, self.w, sf.get_height() + 16)
        pygame.draw.rect(self.screen, palette.BANNER, box, border_radius=6)
        self.screen.blit(sf, sf.get_rect(center=box.center))
        return box.bottom + 8

    def legend(self, y: int) -> int:
        """What the board's marks mean, two per row."""
        col = self.w // 2
        for i, (kind, color, label) in enumerate(palette.LEGEND):
            x = self.x + (i % 2) * col
            legendItem(self.screen, kind, color, (x + 7, y + 7))
            self.screen.blit(font(17).render(label, True, palette.DIM), (x + 18, y))
            if i % 2 == 1 or i == len(palette.LEGEND) - 1:
                y += font(17).get_height() + 3
        return y

    def layout(self, buttons: list[Button], y: int) -> int:
        """Two buttons per row, a long one alone."""
        col = (self.w - 8) // 2
        row: list[Button] = []
        for b in buttons:
            wide = font(20).size(b.label)[0] > col - 16 or b.tone == ButtonTone.primary
            if wide:
                if row:
                    y = self.place(row, y, col)
                    row = []
                b.draw(self.screen, pygame.Rect(self.x, y, self.w, BUTTON_H))
                y += BUTTON_H + 6
            else:
                row.append(b)
                if len(row) == 2:
                    y = self.place(row, y, col)
                    row = []
        if row:
            y = self.place(row, y, col)
        return y

    def toolRow(self, tools: list[Button], y: int) -> int:
        """The tools in one row: an icon button square-ish, the others sharing what's left."""
        iconW = BUTTON_H + 12
        icons = sum(1 for b in tools if b.icon is not None)
        others = len(tools) - icons
        rest = self.w - icons * iconW - 8 * (len(tools) - 1)
        x = self.x
        for b in tools:
            w = iconW if b.icon is not None or not others else rest // others
            b.draw(self.screen, pygame.Rect(x, y, w, BUTTON_H))
            x += w + 8
        return y + BUTTON_H + 6

    def place(self, row: list[Button], y: int, col: int) -> int:
        """A row of buttons `col` wide."""
        for i, b in enumerate(row):
            b.draw(self.screen, pygame.Rect(self.x + i * (col + 8), y, col, BUTTON_H))
        return y + BUTTON_H + 6

    def history(self, y: int, log: EventLog):
        pygame.draw.line(self.screen, palette.DIM, (self.x, y), (WIDTH + PANEL - 14, y))
        y += 6
        rowH = font(19).get_height() + 2
        rows = max(0, (HEIGHT - y - 6) // rowH)
        for line in log.lines[-rows:] if rows else []:
            self.screen.blit(font(19).render(line.text, True, lineColor(line)), (self.x, y))
            y += rowH
