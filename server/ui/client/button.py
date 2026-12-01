from collections.abc import Callable

import pygame

from ui.utils import font

FILL = {
    "normal": (52, 58, 70),
    "primary": (40, 110, 70),
    "chosen": (40, 110, 70),
    "warn": (120, 50, 50),
    "off": (38, 38, 44),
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
        color = (235, 235, 235) if self.enabled else (110, 110, 120)
        sf = font(20).render(text, True, color)
        screen.blit(sf, sf.get_rect(center=rect.center))

    def hit(self, pos) -> bool:
        return self.enabled and self.rect is not None and self.rect.collidepoint(pos)
