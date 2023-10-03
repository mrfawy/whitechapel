import pygame

from components.PoliceTracker import PoliceTracker

from ui.utils import fx, fy, fa


class UIPolice:
    def __init__(self, screen: pygame.Surface, policeTracker: PoliceTracker):
        super(UIPolice, self).__init__()
        self.screen = screen
        self.policeTracker = policeTracker
        self.police_color_map = []

    def draw(self):
        actors = [1, 2, 3, 4, 5]
        for actor, loc in self.policeTracker.policeLoc.items():
            self.draw_police((255, 255, 0, 200), (int(fx(loc.x)), int(fx(loc.y))))

    def draw_police(self, color, center):
        w = int(self.screen.get_rect().width * 0.015)
        self.draw_circle_alpha(self.screen, color, center, w)
        police_sf = pygame.image.load(
            "../client/src/images/police-helmet.png"
        ).convert_alpha()
        police_sf = pygame.transform.scale(police_sf, (w, w))

        police_rc = police_sf.get_rect(center=center)

        self.screen.blit(police_sf, police_rc)

    def draw_circle_alpha(self, surface, color, center, radius):
        target_rect = pygame.Rect(center, (0, 0)).inflate((radius * 2, radius * 2))
        shape_surf = pygame.Surface(target_rect.size, pygame.SRCALPHA)
        pygame.draw.circle(shape_surf, color, (radius, radius), radius)
        surface.blit(shape_surf, target_rect)
