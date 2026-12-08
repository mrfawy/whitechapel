"""The marks drawn on the board, readable on its brown and yellow map."""

import pygame

from whitechapel.ui import palette


def circleAlpha(surface: pygame.Surface, color, center, radius: int, width: int = 0):
    """A (semi-transparent) circle; width > 0 draws a ring."""
    rect = pygame.Rect(center, (0, 0)).inflate((radius * 2, radius * 2))
    shape = pygame.Surface(rect.size, pygame.SRCALPHA)
    pygame.draw.circle(shape, color, (radius, radius), radius, width)
    surface.blit(shape, rect)


def marker(surface: pygame.Surface, color, center, radius: int, outline=palette.OUTLINE_DARK, alpha: int = 255):
    """A filled dot with an outline."""
    circleAlpha(surface, (*outline, alpha), center, radius + 2)
    circleAlpha(surface, (*color[:3], alpha), center, radius)


def ring(surface: pygame.Surface, color, center, radius: int, width: int = 3, outline=palette.OUTLINE_DARK):
    """A ring with a dark edge on both sides."""
    circleAlpha(surface, (*outline, 255), center, radius + 2, width=width + 4)
    circleAlpha(surface, (*color[:3], 255), center, radius, width=width)


def legendItem(surface: pygame.Surface, kind: str, color, center):
    """One legend entry's symbol, drawn as on the board (palette.LEGEND)."""
    if kind == "belief":
        circleAlpha(surface, (*color, 180), center, 7)
    elif kind == "ring":
        ring(surface, color, center, 6, width=2)
    else:
        marker(surface, color, center, 6)
