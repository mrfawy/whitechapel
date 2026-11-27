from typing import Dict, Tuple
import pygame

from ui.utils import image

from components.track.NightTracker import NightTracker


class UINight:
    def __init__(self, screen: pygame.Surface, nightTracker: NightTracker):
        super(UINight, self).__init__()
        self.screen = screen
        self.nightTracker = nightTracker

    def draw(self):
        map: Dict[int, Tuple[int, int]] = {
            0: (1020, 615),
            1: (984, 670),
            2: (957, 760),
            3: (1048, 770),
        }

        w = int(self.screen.get_rect().width * 0.03)
        night_sf = image("move-jack.png", w, w)

        night = self.nightTracker.currentNight

        night_rc = night_sf.get_rect(center=map[night])

        self.screen.blit(night_sf, night_rc)
