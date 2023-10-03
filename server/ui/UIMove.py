from typing import Dict, Tuple
import pygame

from components.MoveTracker import MoveTracker


class UIMove:
    def __init__(self, screen: pygame.Surface, moveTracker: MoveTracker):
        super(UIMove, self).__init__()
        self.screen = screen
        self.moveTracker = moveTracker

        self.font = pygame.font.Font(None, 50)

    def draw(self):
        if not self.moveTracker.currentNightIdx:
            return
        dx = 45
        x, y = 220, 840

        w = int(self.screen.get_rect().width * 0.02)
        move_sf = pygame.image.load(
            "../client/src/images/move-jack.png"
        ).convert_alpha()
        move_sf = pygame.transform.scale(move_sf, (w, w))

        moveIdx = self.moveTracker.currentNightIdx
        x += dx * moveIdx
        print(x, y)

        move_rc = move_sf.get_rect(center=(x, y))

        self.screen.blit(move_sf, move_rc)
