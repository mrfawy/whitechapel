"""The board's marks by name, the legend that explains them, and the officers' tokens."""

import pygame

from whitechapel.env.components.track.actor_type import ActorType
from whitechapel.play.officer_colors import OFFICER_COLORS
from whitechapel.ui import palette
from whitechapel.ui.mark import Mark, circleAlpha
from whitechapel.ui.mark_shape import MarkShape

CRIME_TONIGHT = Mark(MarkShape.dot, palette.CRIME, 11, outline=palette.OUTLINE_LIGHT)
CRIME_EARLIER = Mark(MarkShape.dot, palette.CRIME, 8, alpha=150)  # smaller, see-through
HIDEOUT = Mark(MarkShape.dot, palette.HIDEOUT, 11, outline=palette.OUTLINE_LIGHT)
CLUE = Mark(MarkShape.dot, palette.CLUE, 10)
EMPTY_SEARCH = Mark(MarkShape.ring, palette.CLUE, 10)
FAILED_ARREST = Mark(MarkShape.dot, palette.FAILED_ARREST, 10, outline=palette.OUTLINE_LIGHT)
CLICKABLE = Mark(MarkShape.ring, palette.CLICKABLE, 13)
TOP_SUGGESTION = Mark(MarkShape.ring, palette.SUGGESTED, 18, width=4)  # also the search or arrest awaiting its result
SUGGESTION = Mark(MarkShape.ring, palette.SUGGESTED, 15, width=2)
RANK_BOX = Mark(MarkShape.dot, palette.LABEL_BOX, 9, outline=palette.OUTLINE_LIGHT)  # behind a suggestion's rank
BELIEF_RIM = 2  # a likely spot's ring width
ACTIVE_RING = 3  # the width of the ring around the officer to act

# what the board's marks mean, for the panel's legend
LEGEND: tuple[tuple[Mark, str], ...] = (
    (Mark(MarkShape.belief, palette.LOCATION_BELIEF, 7, alpha=180), "belief: Jack's location"),
    (Mark(MarkShape.belief, palette.HIDEOUT_BELIEF, 7, alpha=180), "belief: hideout"),
    (Mark(MarkShape.dot, palette.CRIME, 6), "crime scene"),
    (Mark(MarkShape.dot, palette.CLUE, 6), "clue"),
    (Mark(MarkShape.ring, palette.CLUE, 6, width=2), "empty search"),
    (Mark(MarkShape.dot, palette.FAILED_ARREST, 6), "failed arrest"),
    (Mark(MarkShape.dot, palette.HIDEOUT, 6), "Jack's hideout (when known)"),
)

OFFICER_ALPHA = 220  # an officer's token lets the map show through a little


def officerToken(surface: pygame.Surface, officer: ActorType, center: tuple[int, int], radius: int) -> None:
    """An officer's token, in its colour: on the board and in a setup being clicked in alike."""
    color = pygame.Color(OFFICER_COLORS[officer])
    circleAlpha(surface, (color.r, color.g, color.b, OFFICER_ALPHA), center, radius)
