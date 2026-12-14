import pygame

from whitechapel.play.game_facts import GameFacts
from whitechapel.ui.assets import image

NIGHT_SQUARES = {0: (1020, 615), 1: (984, 670), 2: (957, 760), 3: (1048, 770)}  # each night's square, on screen


class NightTrackLayer:
    """The pawn on the night track."""

    def __init__(self, screen: pygame.Surface, facts: GameFacts):
        self.screen = screen
        self.facts = facts

    def draw(self):
        w = int(self.screen.get_rect().width * 0.03)
        pawn = image("move-jack.png", w, w)
        self.screen.blit(pawn, pawn.get_rect(center=NIGHT_SQUARES[self.facts.night]))
