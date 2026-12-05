import pygame

from whitechapel.play.game_facts import GameFacts
from whitechapel.ui import palette
from whitechapel.ui.assets import image
from whitechapel.ui.belief_layer import UIBelief
from whitechapel.ui.belief_view import BeliefView
from whitechapel.ui.geometry import HEIGHT, WIDTH
from whitechapel.ui.jack_layer import UIJack
from whitechapel.ui.marks_layer import UIBoardMarks
from whitechapel.ui.move_track import UIMove
from whitechapel.ui.night_track import UINight
from whitechapel.ui.police_layer import UIPolice


class BoardView:
    """The board as the client shows it, in every mode: the map, the police
    belief (as chosen: off, Jack's location, his hideout), Jack's hideout where
    the engine knows it, the public marks, the officers, Jack where the engine
    knows him, and the night and move tracks."""

    def __init__(self, screen: pygame.Surface):
        self.screen = screen

    def draw(self, facts: GameFacts, belief: BeliefView):
        self.screen.fill(palette.BACKGROUND)
        self.screen.blit(image("large_orig.jpg", WIDTH, HEIGHT), (0, 0))
        UIBelief(self.screen, facts.belief).draw(belief)
        jack = UIJack(self.screen, facts)
        jack.drawHideout()
        UIBoardMarks(self.screen, facts).draw()
        UIPolice(self.screen, facts).draw()
        jack.drawJack()
        UINight(self.screen, facts).draw()
        UIMove(self.screen, facts).draw()
