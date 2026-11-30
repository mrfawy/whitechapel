"""Which board location a click means."""

from typing import Optional, Sequence

from ui.utils import xy

RADIUS = 18  # pixels: how close to a location a click must be


def nearest(pos, locations: Sequence, radius: int = RADIUS):
    """The location nearest to the click, within `radius` pixels; None otherwise."""
    best, bestD = None, radius * radius
    for loc in locations:
        x, y = xy(loc)
        d = (x - pos[0]) ** 2 + (y - pos[1]) ** 2
        if d <= bestD:
            best, bestD = loc, d
    return best
