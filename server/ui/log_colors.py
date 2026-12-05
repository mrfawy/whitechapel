"""The running log's colours on the dark panel."""

import pygame

from components.track.actor_type import ActorType
from play.log_line import LogLine
from play.officer_colors import OFFICER_COLORS
from ui import palette


def readable(color) -> pygame.Color:
    """A colour lightened enough to read on the dark panel."""
    return pygame.Color(color).lerp(palette.WHITE, 0.45)


def lineColor(line: LogLine) -> pygame.Color:
    """Jack's lines in his colour, an officer's in theirs, the rest (a night's header) white."""
    if line.actor == ActorType.jack:
        color = palette.LOG_JACK
    elif line.actor is None:
        color = palette.LOG_NIGHT
    else:
        color = OFFICER_COLORS[line.actor]
    return readable(color)
