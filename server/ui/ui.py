#!/usr/bin/env python
"""The pygame board: a god view of one game plus an info panel.

Board: Jack (true position), the officers (colour + number, ring = active), the
police's beliefs (red = Jack's location, green = hideout), public marks (crime
scenes, clues, empty searches, failed arrests), the night and move track.
Panel: night, phase, active player, Jack's moves and tokens, a running log.
"""

from sys import exit

import pygame

from game import Game
from play.event_log import EventLog
from play.game_facts import GameFacts
from ui import palette
from ui.assets import image, startPygame
from ui.belief_layer import BeliefView, UIBelief
from ui.geometry import HEIGHT, PANEL, WIDTH
from ui.jack_layer import UIJack
from ui.marks_layer import UIBoardMarks
from ui.move_track import UIMove
from ui.night_track import UINight
from ui.police_layer import UIPolice
from ui.watch_panel import UIPanel


class UI:
    def __init__(self, game: Game):
        startPygame()
        self.screen = pygame.display.set_mode(size=(WIDTH + PANEL, HEIGHT))
        pygame.display.set_caption("Whitechapel")
        self.clock = pygame.time.Clock()
        self.result = ""  # shown in the panel once the game is over
        self.attach(game)

    def attach(self, game: Game):
        """Follow a (new) game: its state and, from now on, its events."""
        self.game = game
        self.log = EventLog(game)
        self.result = ""

    def draw(self):
        tf, facts = self.game.trackingFacade, GameFacts(self.game)
        self.screen.fill(palette.BACKGROUND)
        self.screen.blit(image("large_orig.jpg", WIDTH, HEIGHT), (0, 0))
        beliefs = UIBelief(self.screen, tf.belief)
        beliefs.draw(BeliefView.hideout)
        beliefs.draw(BeliefView.location)
        jack = UIJack(self.screen, facts)
        jack.drawHideout()
        UIBoardMarks(self.screen, facts).draw()
        UIPolice(self.screen, facts).draw()
        jack.drawJack()
        UINight(self.screen, facts).draw()
        UIMove(self.screen, facts).draw()
        UIPanel(self.screen, self.game, self.log, self.result).draw()

    def render(self):
        for _event in pygame.event.get(pygame.QUIT):  # keep the window responsive
            pygame.quit()
            exit()
        self.draw()
        pygame.display.update()
        self.clock.tick(60)  # FPS
