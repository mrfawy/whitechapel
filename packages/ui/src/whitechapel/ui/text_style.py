from enum import Enum

import pygame

from whitechapel.ui.assets import font

ANTIALIAS = True  # pygame's Font.render takes it by position only


class TextStyle(Enum):
    """The client's text sizes and weights, as (size, bold)."""

    title = (28, True)  # the panel's first line, and what to tell the police at the board
    prompt = (24, True)  # what to do now
    header = (22, False)
    body = (20, False)  # hints, suggestions, messages, buttons
    markNumber = (20, True)  # a number on a board mark: an officer's, a suggestion's rank
    log = (19, False)
    beliefLabel = (18, True)  # a likely spot's probability
    legend = (17, False)
    keyHint = (15, False)  # an icon button's key

    @property
    def font(self) -> pygame.font.Font:
        size, bold = self.value
        return font(size, bold=bold)

    def render(self, text: str, color) -> pygame.Surface:
        return self.font.render(text, ANTIALIAS, color)
