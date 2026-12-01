from dataclasses import dataclass

import pygame

Color = tuple[int, int, int] | pygame.Color


@dataclass(frozen=True)
class PanelLine:
    """A line of text on the panel (the header, a message), in its colour."""

    text: str
    color: Color
