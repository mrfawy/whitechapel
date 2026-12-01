from collections.abc import Callable

import pygame

from ui import palette
from ui.assets import font

FILL = {
    "normal": palette.BUTTON_NORMAL,
    "primary": palette.BUTTON_PRIMARY,
    "chosen": palette.BUTTON_PRIMARY,
    "warn": palette.BUTTON_WARN,
    "off": palette.BUTTON_OFF,
}  # primary: a main action (full width); chosen: a picked option


class Button:
    """A panel button: a label, what it does, and whether it can be pressed now."""

    def __init__(
        self,
        label: str,
        onClick: Callable[[], None],
        tone: str = "normal",
        enabled: bool = True,
        key: str | None = None,
    ):
        self.label = label
        self.onClick = onClick
        self.tone = tone
        self.enabled = enabled
        self.key = key  # a keyboard shortcut shown on the button, e.g. "space"
        self.rect: pygame.Rect | None = None  # set when drawn

    def draw(self, screen: pygame.Surface, rect: pygame.Rect):
        self.rect = rect
        pygame.draw.rect(screen, FILL[self.tone if self.enabled else "off"], rect, border_radius=6)
        text = self.label + (f"  [{self.key}]" if self.key else "")
        color = palette.BUTTON_TEXT if self.enabled else palette.BUTTON_TEXT_OFF
        sf = font(20).render(text, True, color)
        screen.blit(sf, sf.get_rect(center=rect.center))

    def hit(self, pos) -> bool:
        return self.enabled and self.rect is not None and self.rect.collidepoint(pos)
