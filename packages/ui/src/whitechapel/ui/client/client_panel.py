from collections.abc import Sequence

import pygame

from whitechapel.play import Suggestion
from whitechapel.play.event_log import EventLog
from whitechapel.ui import palette
from whitechapel.ui.client.button import Button
from whitechapel.ui.client.button_tone import ButtonTone
from whitechapel.ui.client.icon_button import IconButton
from whitechapel.ui.client.panel_content import PanelContent
from whitechapel.ui.client.panel_line import Color, PanelLine
from whitechapel.ui.geometry import HEIGHT, PANEL, WIDTH
from whitechapel.ui.log_colors import lineColor
from whitechapel.ui.marks import LEGEND
from whitechapel.ui.text_style import TextStyle

BUTTON_H = 34
TOP = 12  # the panel's first line, from its top
LINE_GAP = 4  # below each line of text
SECTION_GAP = 6  # between the panel's parts


class ClientPanel:
    """The panel right of the board: where the game is, what to do now, the
    policy's suggestions, the buttons (the moves, then a row of tools), messages,
    and the running log."""

    def __init__(self, screen: pygame.Surface):
        self.screen = screen
        self.x = WIDTH + 14
        self.w = PANEL - 28

    def text(self, y: int, text: str, color: Color = palette.TEXT, style: TextStyle = TextStyle.header) -> int:
        surface = style.render(text, color)
        self.screen.blit(surface, (self.x, y))
        return y + surface.get_height() + LINE_GAP

    def draw(self, content: PanelContent) -> None:
        pygame.draw.rect(self.screen, palette.PANEL_BACKGROUND, (WIDTH, 0, PANEL, HEIGHT))
        y = self.headerLines(TOP, content.header) + SECTION_GAP
        if content.tell is not None:
            y = self.banner(y, content.tell)
        y = self.text(y, content.prompt, palette.PROMPT, TextStyle.prompt)
        if content.hint is not None:
            y = self.text(y, content.hint, palette.DIM, TextStyle.body)
        y = self.suggestions(y, content.suggestions) + LINE_GAP
        y = self.layout(content.actions, y)
        y = self.toolRow(content.tools, y + SECTION_GAP)
        for line in content.messages:
            y = self.text(y, line.text, line.color, TextStyle.body)
        y = self.legend(y + LINE_GAP)
        self.history(y + LINE_GAP, content.log)

    def headerLines(self, y: int, header: Sequence[PanelLine]) -> int:
        for i, line in enumerate(header):  # the first line is the title
            y = self.text(y, line.text, line.color, TextStyle.title if i == 0 else TextStyle.header)
        return y

    def suggestions(self, y: int, suggestions: list[Suggestion]) -> int:
        if not suggestions:
            return y
        y = self.text(y, "Suggested:", palette.DIM, TextStyle.body)
        for rank, s in enumerate(suggestions, start=1):  # the rank is on the board too
            odds = f"{s.probability:4.0%}  " if s.probability is not None else ""
            y = self.text(y, f"  {rank}.  {odds}{s.label}", palette.TEXT, TextStyle.body)
        return y

    def banner(self, y: int, text: str) -> int:
        """What to answer the police at the board: the one line that can't be missed."""
        sf = TextStyle.title.render(text, palette.WHITE)
        box = pygame.Rect(self.x, y, self.w, sf.get_height() + 16)
        pygame.draw.rect(self.screen, palette.BANNER, box, border_radius=6)
        self.screen.blit(sf, sf.get_rect(center=box.center))
        return box.bottom + 8

    def legend(self, y: int) -> int:
        """What the board's marks mean, two per row."""
        col = self.w // 2
        for i, (mark, label) in enumerate(LEGEND):
            x = self.x + (i % 2) * col
            mark.draw(self.screen, (x + 7, y + 7))
            self.screen.blit(TextStyle.legend.render(label, palette.DIM), (x + 18, y))
            if i % 2 == 1 or i == len(LEGEND) - 1:
                y += TextStyle.legend.font.get_height() + 3
        return y

    def layout(self, buttons: list[Button], y: int) -> int:
        """Two buttons per row, a long one alone."""
        col = (self.w - 8) // 2
        row: list[Button] = []
        for b in buttons:
            wide = TextStyle.body.font.size(b.label)[0] > col - 16 or b.tone == ButtonTone.primary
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
        icons = sum(1 for b in tools if isinstance(b, IconButton))
        others = len(tools) - icons
        rest = self.w - icons * iconW - 8 * (len(tools) - 1)
        x = self.x
        for b in tools:
            w = iconW if isinstance(b, IconButton) or not others else rest // others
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
        rowH = TextStyle.log.font.get_height() + 2
        rows = max(0, (HEIGHT - y - 6) // rowH)
        for line in log.lines[-rows:] if rows else []:
            self.screen.blit(TextStyle.log.render(line.text, lineColor(line)), (self.x, y))
            y += rowH
