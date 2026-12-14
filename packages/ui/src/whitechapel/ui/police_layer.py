import pygame

from whitechapel.play.game_facts import GameFacts
from whitechapel.ui import palette
from whitechapel.ui.assets import image
from whitechapel.ui.geometry import xy
from whitechapel.ui.mark import circleAlpha
from whitechapel.ui.marks import ACTIVE_RING, officerToken
from whitechapel.ui.text_style import TextStyle


class PoliceLayer:
    """Each officer in its own colour with its number; a ring on the active one."""

    def __init__(self, screen: pygame.Surface, facts: GameFacts):
        self.screen = screen
        self.facts = facts

    def draw(self):
        active = self.facts.actor
        r = int(self.screen.get_rect().height * 0.016)
        for officer, loc in self.facts.policePositions.items():
            center = xy(loc)
            officerToken(self.screen, officer, center, r)
            helmet = image("police-helmet.png", r, r)
            self.screen.blit(helmet, helmet.get_rect(center=(center[0], center[1] - 2)))
            num = TextStyle.markNumber.render(str(officer.number), palette.WHITE)
            self.screen.blit(num, (center[0] + r - 4, center[1] - r - 4))
            if officer == active:
                circleAlpha(self.screen, (*palette.WHITE, 255), center, r + 6, width=ACTIVE_RING)
