from enum import Enum

import pygame

from components.graph.jack_location import JackLocation
from components.track.belief_tracker import BeliefTracker
from ui import palette
from ui.assets import font
from ui.geometry import xy
from ui.shapes import circleAlpha, ring


class BeliefView(str, Enum):
    """Which police belief the board shows (the client's belief button cycles them)."""

    off = "off"
    location = "Jack's location"
    hideout = "hideout"

    def next(self) -> "BeliefView":
        order = list(BeliefView)
        return order[(order.index(self) + 1) % len(order)]


class UIBelief:
    """A police belief as an overlay: each spot in a clear colour whose strength
    is its probability: sqrt(p / FULL), so FULL (30%) or more is fully opaque, 5%
    clearly visible and 1% faint; a belief spread evenly over the board stays
    faint, as it should. The likeliest spots also show their probability."""

    FULL = 0.30  # probability drawn fully opaque
    LABELLED = 3  # how many of the likeliest spots show their probability ...
    LABEL_FROM = 0.05  # ... if at least this likely

    def __init__(self, screen: pygame.Surface, beliefTracker: BeliefTracker):
        self.screen = screen
        self.beliefTracker = beliefTracker

    @classmethod
    def strength(cls, p: float) -> float:
        """How strongly a probability is drawn, 0 to 1."""
        return min(1.0, (p / cls.FULL) ** 0.5)

    def draw(self, view: BeliefView):
        if view == BeliefView.off or not self.beliefTracker.enabled:
            return
        if view == BeliefView.location:
            self.overlay(self.beliefTracker.calcBelief(), palette.LOCATION_BELIEF)
        else:
            self.overlay(self.beliefTracker.calcHideoutBelief(), palette.HIDEOUT_BELIEF)

    def overlay(self, belief: dict[JackLocation, float], color):
        spots = sorted(((p, loc) for loc, p in belief.items() if p > 0), key=lambda t: t[0])
        if not spots:
            return
        for p, loc in spots:  # weakest first, so the likeliest are drawn on top
            strength = self.strength(p)
            circleAlpha(self.screen, (*color, int(40 + 215 * strength)), xy(loc), 12)
            if strength > 0.6:
                ring(self.screen, color, xy(loc), 12, width=2)
        for p, loc in spots[-self.LABELLED :]:
            if p < self.LABEL_FROM:
                continue
            x, y = xy(loc)
            text = font(18, True).render(f"{p:.0%}", True, palette.WHITE)
            box = text.get_rect(midleft=(x + 14, y))
            pygame.draw.rect(self.screen, palette.LABEL_BOX, box.inflate(6, 2), border_radius=4)
            self.screen.blit(text, box)
