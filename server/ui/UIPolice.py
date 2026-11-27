import pygame

from components.track.TrackingFacade import TrackingFacade
from ui.utils import circleAlpha, font, image, xy


class UIPolice:
    """Each officer in its own colour with its number; a ring on the active one."""

    def __init__(self, screen: pygame.Surface, tf: TrackingFacade, colors):
        self.screen = screen
        self.trackingFacade = tf
        self.colors = colors  # ActorType -> colour name (Game.policeColorMap)

    def draw(self):
        tf = self.trackingFacade
        active = tf.getActiveActor()
        activeType = active.actorType if active else None
        r = int(self.screen.get_rect().height * 0.016)
        for actorType, loc in tf.policeTracker._policeLoc.items():
            center = xy(loc)
            color = pygame.Color(self.colors.get(actorType, "white"))
            circleAlpha(self.screen, (color.r, color.g, color.b, 220), center, r)
            helmet = image("police-helmet.png", r, r)
            self.screen.blit(helmet, helmet.get_rect(center=(center[0], center[1] - 2)))
            num = font(20, True).render(actorType.value.split("-")[-1], True, (255, 255, 255))
            self.screen.blit(num, (center[0] + r - 4, center[1] - r - 4))
            if actorType == activeType:
                circleAlpha(self.screen, (255, 255, 255, 255), center, r + 6, width=3)
        # the spot the active officer is looking at (search/arrest)
        spot = tf.getActiveSpot()
        if spot:
            circleAlpha(self.screen, (0, 0, 255, 128), xy(spot), 15)
