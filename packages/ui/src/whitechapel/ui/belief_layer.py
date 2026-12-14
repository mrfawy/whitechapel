import pygame

from whitechapel.env.components.graph.graph_facade import GraphFacade
from whitechapel.env.components.graph.jack_location import JackLocation
from whitechapel.env.components.track.belief.police_belief import PoliceBelief
from whitechapel.ui import palette
from whitechapel.ui.belief_view import BeliefView
from whitechapel.ui.geometry import xy
from whitechapel.ui.mark import Mark, circleAlpha
from whitechapel.ui.mark_shape import MarkShape
from whitechapel.ui.marks import BELIEF_RIM
from whitechapel.ui.text_style import TextStyle


class BeliefLayer:
    """A police belief as an overlay: each spot in a clear colour whose strength
    is its probability: sqrt(p / FULL), so FULL (30%) or more is fully opaque, 5%
    clearly visible and 1% faint; a belief spread evenly over the board stays
    faint, as it should. The likeliest spots also show their probability."""

    RADIUS = 12
    FULL = 0.30  # probability drawn fully opaque
    LABELLED = 3  # how many of the likeliest spots show their probability ...
    LABEL_FROM = 0.05  # ... if at least this likely

    def __init__(self, screen: pygame.Surface, belief: PoliceBelief):
        self.screen = screen
        self.belief = belief
        self.spots = GraphFacade().spots()  # index == spot idx

    @classmethod
    def strength(cls, p: float) -> float:
        """How strongly a probability is drawn, 0 to 1."""
        return min(1.0, (p / cls.FULL) ** 0.5)

    def draw(self, view: BeliefView):
        if view == BeliefView.off or not self.belief.tracked:
            return
        if view == BeliefView.location:
            self.overlay(self._bySpot(self.belief.locationBelief()), palette.LOCATION_BELIEF)
        else:
            self.overlay(self._bySpot(self.belief.hideoutBelief()), palette.HIDEOUT_BELIEF)

    def _bySpot(self, belief) -> dict[JackLocation, float]:
        return dict(zip(self.spots, map(float, belief), strict=True))

    def overlay(self, belief: dict[JackLocation, float], color):
        spots = sorted(((p, loc) for loc, p in belief.items() if p > 0), key=lambda t: t[0])
        if not spots:
            return
        for p, loc in spots:  # weakest first, so the likeliest are drawn on top
            strength = self.strength(p)
            circleAlpha(self.screen, (*color, int(40 + 215 * strength)), xy(loc), self.RADIUS)
            if strength > 0.6:
                Mark(MarkShape.ring, color, self.RADIUS, width=BELIEF_RIM).draw(self.screen, xy(loc))
        for p, loc in spots[-self.LABELLED :]:
            if p < self.LABEL_FROM:
                continue
            x, y = xy(loc)
            text = TextStyle.beliefLabel.render(f"{p:.0%}", palette.WHITE)
            box = text.get_rect(midleft=(x + 14, y))
            pygame.draw.rect(self.screen, palette.LABEL_BOX, box.inflate(6, 2), border_radius=4)
            self.screen.blit(text, box)
