import pygame

from components.graph.BoardGraph import BoardGraph, BoardLocation
from components.graph.JackGraph import JackGraph
from components.graph.PoliceGraph import PoliceGraph
from ui.utils import fx


class UIGraph:
    def __init__(
        self,
        screen: pygame.Surface,
        gBoard: BoardGraph,
        gJack: JackGraph,
        gPolice: PoliceGraph,
    ):
        super().__init__()
        self.screen = screen
        self.gBoard = gBoard
        self.gJack = gJack
        self.gPolice = gPolice
        self.font = pygame.font.SysFont(None, 30)

    def draw(self):
        # self.drawGBoard()
        # self.drawGJack()
        # self.drawGPolice()
        pass

    def drawLocations(self, locations: list[BoardLocation], color):
        for loc in locations:
            text_sf = self.font.render(loc.id, False, color)
            text_rc = text_sf.get_rect(center=((int(fx(loc.x)), int(fx(loc.y)))))
            self.screen.blit(text_sf, text_rc)

    def drawGBoard(self):
        self.drawLocations(self.gBoard.getAllLocations(), (255, 255, 255))

    def drawGJack(self):
        self.drawLocations(self.gJack.getAllLocations(), (255, 0, 0))

    def drawGPolice(self):
        self.drawLocations(self.gPolice.getAllLocations(), (0, 0, 255))
