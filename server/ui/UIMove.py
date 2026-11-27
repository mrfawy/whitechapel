from typing import Dict, Tuple
import pygame

from ui.utils import image

from components.track.MoveTracker import MoveTracker


class UIMove:
    def __init__(self, screen: pygame.Surface, moveTracker: MoveTracker):
        super(UIMove, self).__init__()
        self.screen = screen
        self.moveTracker = moveTracker

        self.font = pygame.font.Font(None, 50)

    def draw(self):
        if not self.moveTracker.currentMove:
            return
        dx = 45
        x, y = 220, 840

        w = int(self.screen.get_rect().width * 0.02)
        move_sf = image("move-jack.png", w, w)

        moveIdx = self.moveTracker.currentMove
        x += dx * moveIdx

        move_rc = move_sf.get_rect(center=(x, y))

        self.screen.blit(move_sf, move_rc)
