#!/usr/bin/env python

import pygame
import os
from sys import exit
from Game import Game
from ui.UIJack import UIJack
from ui.UIPolice import UIPolice
from ui.utils import WIDTH, HEIGHT

pygame.init()
screen = pygame.display.set_mode(size=(WIDTH, HEIGHT))
pygame.display.set_caption("White Chapel")
font = pygame.font.Font(None, 50)


class UI:
    def __init__(self, game: Game):
        super(UI, self).__init__()
        self.game = game

    def draw_window(self, screen):
        screen.fill("White")

        bg = pygame.image.load("../client/src/images/large_orig.jpg").convert_alpha()
        bg = pygame.transform.scale(bg, (WIDTH, HEIGHT))
        screen.blit(bg, (0, 0))

    def draw_step(self, screen):
        panel = pygame.Surface((100, 50))
        panel.fill("Red")

        n = pygame.Surface((20, 20))
        n.fill("Blue")
        panel.blit(n, (0, 0))
        screen.blit(panel, (100, 100))

        score = font.render("hello", True, "Yellow")
        screen.blit(score, (WIDTH - 100, 0))

    def draw_nightMarker(self, screen):
        map = {1: (1016, 515), 2: (986, 559), 3: (956, 634), 4: (1048, 647)}

        night_sf = pygame.image.load("../client/src/images/night.png").convert_alpha()
        night_sf = pygame.transform.scale(night_sf, (WIDTH / 40, WIDTH / 40))

        night = 4

        night_rc = night_sf.get_rect(center=(map[night][0], map[night][1]))

        screen.blit(night_sf, night_rc)

    def draw(self, screen):
        self.draw_window(screen)
        self.draw_step(screen)
        UIJack(screen, self.game.jackTracker).draw()
        UIPolice(screen, self.game.policeTracker).draw()
        self.draw_nightMarker(screen)

    def mainloop(self):
        # pygame.init()
        clock = pygame.time.Clock()
        while True:
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    pygame.quit()
                    exit()
                if event.type == pygame.MOUSEBUTTONDOWN:
                    print(pygame.mouse.get_pos())

            self.draw(screen)
            pygame.display.update()
            clock.tick(60)  # FPS
