import logging
from typing import Dict, Tuple
import pygame
from components.ActiveActorTracker import ActiveActorTracker


class UIActiveActor:
    def __init__(self, screen: pygame.Surface, actorTracker: ActiveActorTracker):
        super(UIActiveActor, self).__init__()
        self.screen = screen
        self.actorTracker: ActiveActorTracker = actorTracker
        self.font = pygame.font.SysFont("Comic Sans MS", 30)

    def draw(self):
        if self.actorTracker.activeActor:
            text_sf = self.font.render(
                self.actorTracker.activeActor.actorType, False, (255, 255, 255)
            )
            self.screen.blit(text_sf, (0, 0))
