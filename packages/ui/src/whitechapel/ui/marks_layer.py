import pygame

from whitechapel.play.game_facts import GameFacts
from whitechapel.ui import palette
from whitechapel.ui.geometry import xy
from whitechapel.ui.shapes import marker, ring


class UIBoardMarks:
    """Public marks on the board: crime scenes, clues, empty searches, failed arrests."""

    def __init__(self, screen: pygame.Surface, facts: GameFacts):
        self.screen, self.facts = screen, facts

    def draw(self):
        pr = self.facts.publicRecord
        for loc in pr.crimeScenesEarlier:
            marker(self.screen, palette.CRIME, xy(loc), 8, alpha=150)
        for loc in pr.crimeScenesTonight:
            marker(self.screen, palette.CRIME, xy(loc), 11, outline=palette.OUTLINE_LIGHT)
        for loc in pr.emptyTonight:
            ring(self.screen, palette.CLUE, xy(loc), 10)
        for loc in pr.cluesTonight:
            marker(self.screen, palette.CLUE, xy(loc), 10)
        for loc in pr.failedArrestsTonight:
            marker(self.screen, palette.FAILED_ARREST, xy(loc), 10, outline=palette.OUTLINE_LIGHT)
