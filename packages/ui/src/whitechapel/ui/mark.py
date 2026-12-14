"""The marks drawn on the board, readable on its brown and yellow map."""

from dataclasses import dataclass

import pygame

from whitechapel.ui import palette
from whitechapel.ui.mark_shape import MarkShape

Rgb = tuple[int, int, int]


@dataclass(frozen=True)
class Mark:
    """How one kind of mark looks: its shape, colour and radius; a dot's outline
    and see-through alpha, a ring's width."""

    shape: MarkShape
    color: Rgb
    radius: int
    outline: Rgb = palette.OUTLINE_DARK
    alpha: int = 255
    width: int = 3  # rings only

    def draw(self, surface: pygame.Surface, center: tuple[int, int]) -> None:
        if self.shape == MarkShape.dot:
            circleAlpha(surface, (*self.outline, self.alpha), center, self.radius + 2)
            circleAlpha(surface, (*self.color, self.alpha), center, self.radius)
        elif self.shape == MarkShape.ring:
            circleAlpha(surface, (*self.outline, 255), center, self.radius + 2, width=self.width + 4)
            circleAlpha(surface, (*self.color, 255), center, self.radius, width=self.width)
        else:
            circleAlpha(surface, (*self.color, self.alpha), center, self.radius)


def circleAlpha(surface: pygame.Surface, color, center, radius: int, width: int = 0) -> None:
    """A (semi-transparent) circle; width > 0 draws a ring."""
    rect = pygame.Rect(center, (0, 0)).inflate((radius * 2, radius * 2))
    shape = pygame.Surface(rect.size, pygame.SRCALPHA)
    pygame.draw.circle(shape, color, (radius, radius), radius, width)
    surface.blit(shape, rect)
