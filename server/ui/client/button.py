from collections.abc import Callable

import pygame

from ui import palette
from ui.assets import font
from ui.client.button_tone import ButtonTone


class Button:
    """A panel button: a label, what it does, whether it can be pressed now, and
    its key (a pygame key code, shown on the button). The key acts exactly when
    a click would: only on a button shown and enabled (`Client.onKey`)."""

    def __init__(
        self,
        label: str,
        onClick: Callable[[], None],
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

    def draw(self, screen: pygame.Surface, rect: pygame.Rect):
        self.rect = rect
        pygame.draw.rect(screen, self.tone.fill if self.enabled else palette.BUTTON_OFF, rect, border_radius=6)
        text = self.label + (f"  [{pygame.key.name(self.key)}]" if self.key is not None else "")
        color = palette.BUTTON_TEXT if self.enabled else palette.BUTTON_TEXT_OFF
        sf = font(20).render(text, True, color)
        screen.blit(sf, sf.get_rect(center=rect.center))

    def hit(self, pos) -> bool:
        return self.enabled and self.rect is not None and self.rect.collidepoint(pos)

    def answers(self, key: int) -> bool:
        """Whether this key presses the button now."""
        return self.enabled and self.key == key
