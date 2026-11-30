from typing import Dict

import pygame

from components.graph.JackLocation import JackLocation
from components.track.BeliefTracker import BeliefTracker
from components.track.JackTracker import JackTracker
from ui import palette
from ui.utils import circleAlpha, fa, image, marker, xy


class UIJack:
    """Jack (the true position: this is a god view), his hideout and the police beliefs."""

    def __init__(self, screen: pygame.Surface, jackTracker: JackTracker, beliefTracker: BeliefTracker):
        self.screen = screen
        self.jackTracker = jackTracker
        self.beliefTracker = beliefTracker

    def draw(self):
        if self.beliefTracker.enabled:  # off in police_belief=False runs
            self.draw_belief(self.beliefTracker.calcHideoutBelief(), palette.HIDEOUT_BELIEF)
        if self.jackTracker.jackGoal:  # the real hideout (only where the engine knows it)
            marker(self.screen, palette.HIDEOUT, xy(self.jackTracker.jackGoal), 11, outline=palette.OUTLINE_LIGHT)
        if self.beliefTracker.enabled:
            self.draw_belief(self.beliefTracker.calcBelief(), palette.LOCATION_BELIEF)

    def draw_belief(self, belief: Dict[JackLocation, float], color):
        for loc, prob in belief.items():
            if prob > 0:
                circleAlpha(self.screen, (*color, max(30, int(fa(prob)))), xy(loc), 10)

    def draw_jack(self):
        if not self.jackTracker.jackLoc:
            return
        w = int(self.screen.get_rect().height * 0.035)
        jack = image("jack-ripper.png", w, w)
        self.screen.blit(jack, jack.get_rect(center=xy(self.jackTracker.jackLoc)))
