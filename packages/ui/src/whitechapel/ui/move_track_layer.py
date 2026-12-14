import pygame

from whitechapel.play.game_facts import GameFacts
from whitechapel.ui.assets import image

FIRST_SQUARE = (220, 840)  # where the move track's square 0 would be, on screen
SQUARE_STEP = 45  # pixels between squares


class MoveTrackLayer:
    """Jack's pawn on the move track."""

    def __init__(self, screen: pygame.Surface, facts: GameFacts):
        self.screen = screen
        self.facts = facts

    def draw(self):
        square = self.facts.moveTrack
        if not square:
            return
        w = int(self.screen.get_rect().width * 0.02)
        pawn = image("move-jack.png", w, w)
        x, y = FIRST_SQUARE
        self.screen.blit(pawn, pawn.get_rect(center=(x + SQUARE_STEP * square, y)))
