import pygame

from components.track.tracking_facade import TrackingFacade
from play.labels import officerNumber
from ui import palette
from ui.assets import font, image
from ui.geometry import xy
from ui.shapes import circleAlpha


class UIPolice:
    """Each officer in its own colour with its number; a ring on the active one."""

    def __init__(self, screen: pygame.Surface, tf: TrackingFacade):
        self.screen = screen
        self.trackingFacade = tf

    def draw(self):
        tf = self.trackingFacade
        active = tf.getActiveActor()
        activeType = active.actorType if active else None
        r = int(self.screen.get_rect().height * 0.016)
        for actorType, loc in tf.policePositions().items():
            center = xy(loc)
            color = pygame.Color(palette.OFFICER_COLORS[actorType])
            circleAlpha(self.screen, (color.r, color.g, color.b, 220), center, r)
            helmet = image("police-helmet.png", r, r)
            self.screen.blit(helmet, helmet.get_rect(center=(center[0], center[1] - 2)))
            num = font(20, True).render(officerNumber(actorType), True, palette.WHITE)
            self.screen.blit(num, (center[0] + r - 4, center[1] - r - 4))
            if actorType == activeType:
                circleAlpha(self.screen, (*palette.WHITE, 255), center, r + 6, width=3)
