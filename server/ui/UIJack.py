import logging
import pygame

from components.JackTracker import JackTracker
import ui
from ui.utils import fx, fy, fa

import pygame


class UIJack:
    def __init__(self, screen: pygame.Surface, jackTracker: JackTracker):
        super(UIJack, self).__init__()
        self.screen = screen
        self.jackTracker = jackTracker

    def draw(self):
        self.draw_jack_loc_belief()
        self.draw_jack_goal_belief()
        self.draw_jack()

    def draw_jack_goal_belief(self):
        for loc, prob in self.jackTracker.jackGoal_belief.items():
            self.draw_circle_alpha(
                self.screen,
                (0, 255, 0, 40 * int(fa(prob))),
                (int(fx(loc.x)), int(fx(loc.y))),
                10,
            )

        # draw exact goal
        goal = self.jackTracker.jackGoal
        self.draw_circle_alpha(
            self.screen,
            (0, 255, 0, 255),  # full color
            (int(fx(goal.x)), int(fx(goal.y))),
            10,
        )

    def draw_jack_loc_belief(self):
        from scipy.interpolate import interp1d

        f = interp1d([0, 1], [0, 255])
        b = [0.1, 0.2, 0.5, 0.2]
        for bi in b:
            self.draw_circle_alpha(
                self.screen,
                (255, 0, 0, int(f(bi))),
                (200, 200),
                10,
            )

    def draw_jack(self):
        if not self.jackTracker.jackLoc:
            return
        w = int(self.screen.get_rect().width * 0.03)
        jack_sf = pygame.image.load(
            "../client/src/images/jack-ripper.png"
        ).convert_alpha()
        jack_sf = pygame.transform.scale(jack_sf, (w, w))

        x, y = self.jackTracker.jackLoc.x, self.jackTracker.jackLoc.y
        x, y = fx(x), fy(y)
        # logging.info(f"jack drawn at: {x},{y}")

        jack_rc = jack_sf.get_rect(center=(x, y))

        self.screen.blit(jack_sf, jack_rc)

    def draw_circle_alpha(self, surface, color, center, radius):
        target_rect = pygame.Rect(center, (0, 0)).inflate((radius * 2, radius * 2))
        shape_surf = pygame.Surface(target_rect.size, pygame.SRCALPHA)
        pygame.draw.circle(shape_surf, color, (radius, radius), radius)
        surface.blit(shape_surf, target_rect)
