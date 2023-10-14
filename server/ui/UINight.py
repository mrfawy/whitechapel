from typing import Dict, Tuple
import pygame

from components.track.NightTracker import NightTracker


class UINight:
    def __init__(self, screen: pygame.Surface, nightTracker: NightTracker):
        super(UINight, self).__init__()
        self.screen = screen
        self.nightTracker = nightTracker

    def draw(self):
        map: Dict[int, Tuple[int, int]] = {
            1: (1020, 615),
            2: (984, 670),
            3: (957, 760),
            4: (1048, 770),
        }

        w = int(self.screen.get_rect().width * 0.03)
        night_sf = pygame.image.load(
            "../client/src/images/move-jack.png"
        ).convert_alpha()
        night_sf = pygame.transform.scale(night_sf, (w, w))

        night = self.nightTracker.currentNight

        night_rc = night_sf.get_rect(center=map[night])

        self.screen.blit(night_sf, night_rc)
