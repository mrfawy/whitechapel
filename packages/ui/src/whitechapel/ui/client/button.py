from collections.abc import Callable

import pygame

from whitechapel.ui import palette
from whitechapel.ui.assets import font
from whitechapel.ui.client.button_icon import ButtonIcon
from whitechapel.ui.client.button_tone import ButtonTone


class Button:
    """A panel button: a label, what it does, whether it can be pressed now, and
    its key (a pygame key code, shown on the button). The key acts exactly when
    a click would: only on a button shown and enabled (`Client.onKey`). A button
    with an icon shows the icon instead of its label, and its key small in a corner."""

    def __init__(
        self,
        label: str,
        onClick: Callable[[], None],
        tone: ButtonTone = ButtonTone.normal,
        enabled: bool = True,
        key: int | None = None,
        icon: ButtonIcon | None = None,
    ):
        self.label = label
        self.onClick = onClick
        self.tone = tone
        self.enabled = enabled
        self.key = key
        self.icon = icon
        self.rect: pygame.Rect | None = None  # set when drawn

    def draw(self, screen: pygame.Surface, rect: pygame.Rect):
        self.rect = rect
        pygame.draw.rect(screen, self.tone.fill if self.enabled else palette.BUTTON_OFF, rect, border_radius=6)
        color = palette.BUTTON_TEXT if self.enabled else palette.BUTTON_TEXT_OFF
        if self.icon is not None:
            self.icon.draw(screen, rect, color)
            if self.key is not None:
                hint = font(15).render(pygame.key.name(self.key), True, palette.BUTTON_TEXT_OFF)
                screen.blit(hint, hint.get_rect(bottomright=(rect.right - 4, rect.bottom - 2)))
            return
        text = self.label + (f"  [{pygame.key.name(self.key)}]" if self.key is not None else "")
        sf = font(20).render(text, True, color)
        screen.blit(sf, sf.get_rect(center=rect.center))

    def hit(self, pos) -> bool:
        return self.enabled and self.rect is not None and self.rect.collidepoint(pos)

    def answers(self, key: int) -> bool:
        """Whether this key presses the button now."""
        return self.enabled and self.key == key
