from collections.abc import Callable

import pygame

from whitechapel.ui import palette
from whitechapel.ui.client.button import Button
from whitechapel.ui.client.button_icon import ButtonIcon
from whitechapel.ui.client.panel_line import Color
from whitechapel.ui.text_style import TextStyle


class IconButton(Button):
    """A button that shows its icon instead of its label (named after the
    icon: "Undo"), its key small in a corner."""

    def __init__(self, icon: ButtonIcon, onClick: Callable[[], None], *, enabled: bool = True, key: int | None = None):
        super().__init__(icon.value.capitalize(), onClick, enabled=enabled, key=key)
        self.icon = icon

    def drawFace(self, screen: pygame.Surface, rect: pygame.Rect, color: Color) -> None:
        self.icon.draw(screen, rect, color)
        if self.key is not None:
            hint = TextStyle.keyHint.render(pygame.key.name(self.key), palette.BUTTON_TEXT_OFF)
            screen.blit(hint, hint.get_rect(bottomright=(rect.right - 4, rect.bottom - 2)))
