import pygame

from whitechapel.play.game_facts import GameFacts
from whitechapel.ui.geometry import xy
from whitechapel.ui.marks import CLUE, CRIME_EARLIER, CRIME_TONIGHT, EMPTY_SEARCH, FAILED_ARREST


class MarksLayer:
    """Public marks on the board: crime scenes, clues, empty searches, failed arrests."""

    def __init__(self, screen: pygame.Surface, facts: GameFacts):
        self.screen, self.facts = screen, facts

    def draw(self):
        pr = self.facts.publicRecord
        for loc in pr.crimeScenesEarlier:
            CRIME_EARLIER.draw(self.screen, xy(loc))
        for loc in pr.crimeScenesTonight:
            CRIME_TONIGHT.draw(self.screen, xy(loc))
        for loc in pr.emptyTonight:
            EMPTY_SEARCH.draw(self.screen, xy(loc))
        for loc in pr.cluesTonight:
            CLUE.draw(self.screen, xy(loc))
        for loc in pr.failedArrestsTonight:
            FAILED_ARREST.draw(self.screen, xy(loc))
