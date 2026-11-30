from functools import lru_cache
from pathlib import Path

import pygame
from scipy.interpolate import interp1d

IMAGES = Path(__file__).resolve().parents[2] / "client" / "src" / "images"

# original dim: 2090x1410
WIDTH = 1280  # the board
HEIGHT = 864
PANEL = 400  # the info panel to the right of the board
fx = interp1d([0, 2070], [0, WIDTH])
fy = interp1d([0, 1410], [0, HEIGHT])

fa = interp1d([0, 1], [0, 255])  # interpolate prob to alpha transparency


def xy(loc):
    """Board coordinates of a spot or crossing, on screen."""
    return int(fx(loc.x)), int(fy(loc.y))


@lru_cache(maxsize=None)
def image(name: str, w: int, h: int) -> pygame.Surface:
    """An image from client/src/images, loaded and scaled once."""
    return pygame.transform.scale(pygame.image.load(str(IMAGES / name)).convert_alpha(), (w, h))


@lru_cache(maxsize=None)
def font(size: int, bold: bool = False) -> pygame.font.Font:
    f = pygame.font.Font(None, size)
    f.set_bold(bold)
    return f


def circleAlpha(surface: pygame.Surface, color, center, radius: int, width: int = 0):
    """A (semi-transparent) circle; width > 0 draws a ring."""
    rect = pygame.Rect(center, (0, 0)).inflate((radius * 2, radius * 2))
    shape = pygame.Surface(rect.size, pygame.SRCALPHA)
    pygame.draw.circle(shape, color, (radius, radius), radius, width)
    surface.blit(shape, rect)


def startPygame():
    """Start pygame for a window. The font and image caches only hold objects of
    the current pygame session: fonts from before a pygame.quit() crash when used."""
    pygame.init()
    pygame.font.init()
    font.cache_clear()
    image.cache_clear()


def marker(surface: pygame.Surface, color, center, radius: int, outline=(20, 16, 24), alpha: int = 255):
    """A filled dot with an outline, readable on the brown and yellow map."""
    circleAlpha(surface, (*outline, alpha), center, radius + 2)
    circleAlpha(surface, (*color[:3], alpha), center, radius)


def legendItem(surface: pygame.Surface, kind: str, color, center):
    """One legend entry's symbol, drawn as on the board (palette.LEGEND)."""
    if kind == "belief":
        circleAlpha(surface, (*color, 180), center, 7)
    elif kind == "ring":
        ring(surface, color, center, 6, width=2)
    else:
        marker(surface, color, center, 6)


def ring(surface: pygame.Surface, color, center, radius: int, width: int = 3, outline=(20, 16, 24)):
    """A ring with a dark edge on both sides, readable on the brown and yellow map."""
    circleAlpha(surface, (*outline, 255), center, radius + 2, width=width + 4)
    circleAlpha(surface, (*color[:3], 255), center, radius, width=width)
