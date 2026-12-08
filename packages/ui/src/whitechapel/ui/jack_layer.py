import pygame

from whitechapel.play.game_facts import GameFacts
from whitechapel.ui import palette
from whitechapel.ui.assets import image
from whitechapel.ui.geometry import xy
from whitechapel.ui.shapes import marker


class UIJack:
    """Jack and his hideout, where the engine knows them (a god view, or the
    Jack player's own view); the police beliefs are UIBelief."""

    def __init__(self, screen: pygame.Surface, facts: GameFacts):
        self.screen = screen
        self.facts = facts

    def drawHideout(self):
        hideout = self.facts.hideout
        if hideout:
            marker(self.screen, palette.HIDEOUT, xy(hideout), 11, outline=palette.OUTLINE_LIGHT)

    def drawJack(self):
        loc = self.facts.jackSpot
        if not loc:
            return
        w = int(self.screen.get_rect().height * 0.035)
        jack = image("jack-ripper.png", w, w)
        self.screen.blit(jack, jack.get_rect(center=xy(loc)))
