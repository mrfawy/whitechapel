import logging
from typing import Dict
import pygame
from components.graph.JackGraph import JackLocation

from components.track.JackTracker import JackTracker
from components.track.BeliefTracker import BeliefTracker
import ui
from ui.utils import fx, fy, fa


class UIJack:
    def __init__(
        self, screen: pygame.Surface, jackTracker: JackTracker, beliefTracker: BeliefTracker
    ):
        super(UIJack, self).__init__()
        self.screen = screen
        self.jackTracker = jackTracker
        self.beliefTracker = beliefTracker

    def draw(self):
        self.draw_jack_goal_belief()
        self.draw_jack_loc_belief()
        self.draw_jack()

    def draw_belief(self, belief: Dict[JackLocation, float], r, g, b):
        for loc, prob in belief.items():
            self.draw_circle_alpha(
                self.screen,
                (r, g, b, max(30, int(fa(prob)))),
                (int(fx(loc.x)), int(fx(loc.y))),
                10,
            )

    def draw_jack_goal_belief(self):
        self.draw_belief(self.beliefTracker.calcHideoutBelief(), 0, 255, 0)
        goal = {self.jackTracker.jackGoal: 1.0}  # prob is 1
        self.draw_belief(goal, 0, 255, 0)

    def draw_jack_loc_belief(self):
        self.draw_belief(self.beliefTracker.calcBelief(), 255, 0, 0)

    def draw_jack(self):
        if not self.jackTracker.jackLoc:
            return
        w = int(self.screen.get_rect().width * 0.02)
        jack_sf = pygame.image.load(
            "../client/src/images/jack-ripper.png"
        ).convert_alpha()
        jack_sf = pygame.transform.scale(jack_sf, (w, w))

        x, y = self.jackTracker.jackLoc.x, self.jackTracker.jackLoc.y
        x, y = fx(x), fy(y)

        jack_rc = jack_sf.get_rect(center=(x, y))

        self.screen.blit(jack_sf, jack_rc)

    def draw_circle_alpha(self, surface, color, center, radius):
        target_rect = pygame.Rect(center, (0, 0)).inflate((radius * 2, radius * 2))
        shape_surf = pygame.Surface(target_rect.size, pygame.SRCALPHA)
        pygame.draw.circle(shape_surf, color, (radius, radius), radius)
        surface.blit(shape_surf, target_rect)
