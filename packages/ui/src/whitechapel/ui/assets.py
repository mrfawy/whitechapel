"""The images and fonts the pygame client draws with, loaded once per pygame session.
The images are the web client's (packages/web/src/images), copied into this package
so that it draws from its own files when installed."""

from functools import cache
from pathlib import Path

import pygame

IMAGES = Path(__file__).resolve().parent / "images"


@cache
def image(name: str, w: int, h: int) -> pygame.Surface:
    """An image from images/, loaded and scaled once."""
    return pygame.transform.scale(pygame.image.load(str(IMAGES / name)).convert_alpha(), (w, h))


@cache
def font(size: int, *, bold: bool = False) -> pygame.font.Font:
    f = pygame.font.Font(None, size)
    f.set_bold(bold)
    return f


def startPygame():
    """Start pygame for a window. The font and image caches only hold objects of
    the current pygame session: fonts from before a pygame.quit() crash when used."""
    pygame.init()
    pygame.font.init()
    font.cache_clear()
    image.cache_clear()
