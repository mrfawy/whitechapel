#!/usr/bin/env python

import pygame
import os
from sys import exit
from Game import Game
from ui.UIActiveActor import UIActiveActor
from ui.UIGraph import UIGraph
from ui.UIJack import UIJack
from ui.UIMove import UIMove
from ui.UINight import UINight
from ui.UIPolice import UIPolice
from ui.utils import WIDTH, HEIGHT


class UI:
    def __init__(self, game: Game):
        super(UI, self).__init__()
        self.game = game

        self.screen = pygame.display.set_mode(size=(WIDTH, HEIGHT))

        pygame.init()
        pygame.font.init()

        pygame.display.set_caption("White Chapel")

        self.clock = pygame.time.Clock()

    def draw_window(self):
        self.screen.fill("White")

        bg = pygame.image.load("../client/src/images/large_orig.jpg").convert_alpha()
        bg = pygame.transform.scale(bg, (WIDTH, HEIGHT))
        self.screen.blit(bg, (0, 0))

    def draw(self):
        self.draw_window()
        UIJack(
            self.screen,
            self.game.trackingFacade.jackTracker,
            self.game.trackingFacade.beliefTracker,
        ).draw()
        UIPolice(self.screen, self.game.trackingFacade).draw()
        UINight(self.screen, self.game.trackingFacade.nightTracker).draw()
        UIMove(self.screen, self.game.trackingFacade.moveTracker).draw()
        UIActiveActor(self.screen, self.game.trackingFacade.activeActorTracker).draw()
        UIGraph(
            self.screen,
            self.game.graphFacade.gBoard,
            self.game.graphFacade.gJack,
            self.game.graphFacade.gPolice,
        ).draw()

    def render(self):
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
