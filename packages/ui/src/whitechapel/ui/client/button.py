from collections.abc import Callable

import pygame

from whitechapel.ui import palette
from whitechapel.ui.client.button_tone import ButtonTone
from whitechapel.ui.client.panel_line import Color
from whitechapel.ui.text_style import TextStyle


class Button:
    """A panel button: a label, what it does, whether it can be pressed now, and
    its key (a pygame key code, shown on the button). The key acts exactly when
    a click would: only on a button shown and enabled (`Client.onKey`)."""

    def __init__(
        self,
        label: str,
        onClick: Callable[[], None],
        *,
        tone: ButtonTone = ButtonTone.normal,
        enabled: bool = True,
        key: int | None = None,
    ):
        self.label = label
        self.onClick = onClick
        self.tone = tone
        self.enabled = enabled
        self.key = key
        self.rect: pygame.Rect | None = None  # set when drawn

    def draw(self, screen: pygame.Surface, rect: pygame.Rect) -> None:
        self.rect = rect
        pygame.draw.rect(screen, self.tone.fill if self.enabled else palette.BUTTON_OFF, rect, border_radius=6)
        self.drawFace(screen, rect, palette.BUTTON_TEXT if self.enabled else palette.BUTTON_TEXT_OFF)

    def drawFace(self, screen: pygame.Surface, rect: pygame.Rect, color: Color) -> None:
        """What the button shows: its label, and its key."""
        text = self.label + (f"  [{pygame.key.name(self.key)}]" if self.key is not None else "")
        surface = TextStyle.body.render(text, color)
        screen.blit(surface, surface.get_rect(center=rect.center))

    def hit(self, pos) -> bool:
        return self.enabled and self.rect is not None and self.rect.collidepoint(pos)

    def answers(self, key: int) -> bool:
        """Whether this key presses the button now."""
        return self.enabled and self.key == key
