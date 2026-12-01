import pygame

from components.track.tracking_facade import TrackingFacade
from ui import palette
from ui.assets import image
from ui.geometry import xy
from ui.shapes import marker


class UIJack:
    """Jack and his hideout, where the engine knows them (a god view, or the
    Jack player's own view); the police beliefs are UIBelief."""

    def __init__(self, screen: pygame.Surface, tf: TrackingFacade):
        self.screen = screen
        self.tf = tf

    def draw(self):
        goal = self.tf.getJackGoal()
        if goal:  # the real hideout (only where the engine knows it)
            marker(self.screen, palette.HIDEOUT, xy(goal), 11, outline=palette.OUTLINE_LIGHT)

    def draw_jack(self):
        loc = self.tf.getJackLoc()
        if not loc:
            return
        w = int(self.screen.get_rect().height * 0.035)
        jack = image("jack-ripper.png", w, w)
        self.screen.blit(jack, jack.get_rect(center=xy(loc)))
