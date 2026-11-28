from typing import Dict

import pygame

from components.graph.JackLocation import JackLocation
from components.track.BeliefTracker import BeliefTracker
from components.track.JackTracker import JackTracker
from ui.utils import circleAlpha, fa, image, xy


class UIJack:
    """Jack (the true position: this is a god view), his hideout and the police beliefs."""

    def __init__(self, screen: pygame.Surface, jackTracker: JackTracker, beliefTracker: BeliefTracker):
        self.screen = screen
        self.jackTracker = jackTracker
        self.beliefTracker = beliefTracker

    def draw(self):
        if self.beliefTracker.enabled:  # off in police_belief=False runs
            self.draw_belief(self.beliefTracker.calcHideoutBelief(), 0, 255, 0)
        if self.jackTracker.jackGoal:
            self.draw_belief({self.jackTracker.jackGoal: 1.0}, 0, 255, 0)  # the real hideout
        if self.beliefTracker.enabled:
            self.draw_belief(self.beliefTracker.calcBelief(), 255, 0, 0)

    def draw_belief(self, belief: Dict[JackLocation, float], r, g, b):
        for loc, prob in belief.items():
            if prob > 0:
                circleAlpha(self.screen, (r, g, b, max(30, int(fa(prob)))), xy(loc), 10)

    def draw_jack(self):
        if not self.jackTracker.jackLoc:
            return
        w = int(self.screen.get_rect().height * 0.035)
        jack = image("jack-ripper.png", w, w)
        self.screen.blit(jack, jack.get_rect(center=xy(self.jackTracker.jackLoc)))
