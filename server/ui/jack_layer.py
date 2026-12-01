import pygame

from components.track.jack_tracker import JackTracker
from ui import palette
from ui.utils import image, marker, xy


class UIJack:
    """Jack and his hideout, where the engine knows them (a god view, or the
    Jack player's own view); the police beliefs are UIBelief."""

    def __init__(self, screen: pygame.Surface, jackTracker: JackTracker):
        self.screen = screen
        self.jackTracker = jackTracker

    def draw(self):
        if self.jackTracker.jackGoal:  # the real hideout (only where the engine knows it)
            marker(self.screen, palette.HIDEOUT, xy(self.jackTracker.jackGoal), 11, outline=palette.OUTLINE_LIGHT)

    def draw_jack(self):
        if not self.jackTracker.jackLoc:
            return
        w = int(self.screen.get_rect().height * 0.035)
        jack = image("jack-ripper.png", w, w)
        self.screen.blit(jack, jack.get_rect(center=xy(self.jackTracker.jackLoc)))
