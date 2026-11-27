"""Public marks on the board: crime scenes, clues, empty searches, failed arrests."""

import pygame

from ui.utils import circleAlpha, xy


class UIBoardMarks:
    def __init__(self, screen: pygame.Surface, tf):
        self.screen, self.tf = screen, tf

    def draw(self):
        pr = self.tf.publicRecord
        for loc in pr.crimeScenesEarlier:
            circleAlpha(self.screen, (255, 140, 0, 120), xy(loc), 9)
        for loc in pr.crimeScenesTonight:
            circleAlpha(self.screen, (255, 140, 0, 230), xy(loc), 11)
        for loc in pr.emptyTonight:
            circleAlpha(self.screen, (255, 255, 255, 230), xy(loc), 9, width=3)
        for loc in pr.cluesTonight:
            circleAlpha(self.screen, (255, 255, 255, 230), xy(loc), 9)
        for loc in pr.failedArrestsTonight:
            circleAlpha(self.screen, (200, 0, 200, 220), xy(loc), 9, width=4)
