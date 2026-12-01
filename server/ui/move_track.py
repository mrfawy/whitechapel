import pygame

from components.track.tracking_facade import TrackingFacade
from ui.assets import image


class UIMove:
    def __init__(self, screen: pygame.Surface, tf: TrackingFacade):
        super().__init__()
        self.screen = screen
        self.tf = tf

        self.font = pygame.font.Font(None, 50)

    def draw(self):
        if not self.tf.getMove():
            return
        dx = 45
        x, y = 220, 840

        w = int(self.screen.get_rect().width * 0.02)
        move_sf = image("move-jack.png", w, w)

        moveIdx = self.tf.getMove()
        x += dx * moveIdx

        move_rc = move_sf.get_rect(center=(x, y))

        self.screen.blit(move_sf, move_rc)
