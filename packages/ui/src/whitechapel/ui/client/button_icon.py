import math
from enum import Enum

import pygame

from whitechapel.ui.client.panel_line import Color


class ButtonIcon(Enum):
    """A picture drawn in place of a button's label, for the buttons every
    program has: undo is a curved arrow turning back to the left, redo the same
    arrow turning right. Drawn with lines, since pygame's default font has no
    arrow glyphs."""

    undo = "undo"
    redo = "redo"

    def draw(self, screen: pygame.Surface, rect: pygame.Rect, color: Color):
        size = min(rect.h - 10, 24)
        shape = pygame.Surface((size, size), pygame.SRCALPHA)
        arrow(shape, color)
        if self == ButtonIcon.redo:
            shape = pygame.transform.flip(shape, flip_x=True, flip_y=False)
        screen.blit(shape, shape.get_rect(center=rect.center))


def arrow(shape: pygame.Surface, color: Color):
    """The undo arrow of most programs on `shape`: a head pointing left, its
    shaft running right and bending down and back round, like a hook."""
    size = shape.get_width()
    width = max(2, size // 8)
    top, bottom = size * 0.32, size * 0.86
    radius = (bottom - top) / 2
    bend = size * 0.58  # where the shaft starts to bend
    angles = [math.pi * i / 12 for i in range(13)]  # from the top of the bend round to its bottom
    curve = [(bend + radius * math.sin(angle), top + radius - radius * math.cos(angle)) for angle in angles]
    points = [(size * 0.3, top), *curve, (size * 0.36, bottom)]
    pygame.draw.lines(shape, color, closed=False, points=points, width=width)
    head = size * 0.22
    tip = size * 0.08
    pygame.draw.polygon(shape, color, [(tip, top), (tip + head, top - head), (tip + head, top + head)])
