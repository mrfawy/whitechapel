import pygame

from whitechapel.play.game_facts import GameFacts
from whitechapel.ui import palette
from whitechapel.ui.assets import image
from whitechapel.ui.belief_layer import BeliefLayer
from whitechapel.ui.belief_view import BeliefView
from whitechapel.ui.geometry import HEIGHT, WIDTH
from whitechapel.ui.jack_layer import JackLayer
from whitechapel.ui.marks_layer import MarksLayer
from whitechapel.ui.move_track_layer import MoveTrackLayer
from whitechapel.ui.night_track_layer import NightTrackLayer
from whitechapel.ui.police_layer import PoliceLayer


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
        BeliefLayer(self.screen, facts.belief).draw(belief)
        jack = JackLayer(self.screen, facts)
        jack.drawHideout()
        MarksLayer(self.screen, facts).draw()
        PoliceLayer(self.screen, facts).draw()
        jack.drawJack()
        NightTrackLayer(self.screen, facts).draw()
        MoveTrackLayer(self.screen, facts).draw()
