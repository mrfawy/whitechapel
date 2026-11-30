#!/usr/bin/env python
"""The pygame board: a god view of one game plus an info panel.

Board: Jack (true position), the officers (colour + number, ring = active), the
police's beliefs (red = Jack's location, green = hideout), public marks (crime
scenes, clues, empty searches, failed arrests), the night and move track.
Panel: night, phase, active player, Jack's moves and tokens, a running log.
"""

from sys import exit

import pygame

from Game import Game
from ui.UIBelief import BeliefView, UIBelief
from ui.UIBoardMarks import UIBoardMarks
from ui.UIEventLog import EventLog
from ui.UIGraph import UIGraph
from ui.UIJack import UIJack
from ui.UIMove import UIMove
from ui.UINight import UINight
from ui.UIPanel import UIPanel
from ui.UIPolice import UIPolice
from ui.utils import HEIGHT, PANEL, WIDTH, image, startPygame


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
        self.graph = UIGraph(self.screen, game.graphFacade.gBoard, game.graphFacade.gJack,
                             game.graphFacade.gPolice)

    def draw(self):
        tf = self.game.trackingFacade
        self.screen.fill("black")
        self.screen.blit(image("large_orig.jpg", WIDTH, HEIGHT), (0, 0))
        beliefs = UIBelief(self.screen, tf.beliefTracker)
        beliefs.draw(BeliefView.hideout)
        beliefs.draw(BeliefView.location)
        jack = UIJack(self.screen, tf.jackTracker)
        jack.draw()  # the real hideout
        UIBoardMarks(self.screen, tf).draw()
        UIPolice(self.screen, tf, self.game.policeColorMap).draw()
        jack.draw_jack()
        UINight(self.screen, tf.nightTracker).draw()
        UIMove(self.screen, tf.moveTracker).draw()
        self.graph.draw()
        UIPanel(self.screen, self.game, self.log, self.result).draw()

    def render(self):
        for event in pygame.event.get(pygame.QUIT):  # keep the window responsive
            pygame.quit()
            exit()
        self.draw()
        pygame.display.update()
        self.clock.tick(60)  # FPS

    def mainloop(self):
        while True:
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    pygame.quit()
                    exit()
                if event.type == pygame.MOUSEBUTTONDOWN:
                    print(pygame.mouse.get_pos())
            self.render()
