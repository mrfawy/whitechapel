"""Public marks on the board: crime scenes, clues, empty searches, failed arrests."""

import pygame

from ui import palette
from ui.geometry import xy
from ui.shapes import marker, ring


class UIBoardMarks:
    def __init__(self, screen: pygame.Surface, tf):
        self.screen, self.tf = screen, tf

    def draw(self):
        pr = self.tf.publicRecord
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
