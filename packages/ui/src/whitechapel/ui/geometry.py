"""Where things are on screen: the window's layout and the board's coordinates."""

from whitechapel.env.components.graph.board_location import BoardLocation

WIDTH = 1280  # the board
HEIGHT = 864
PANEL = 400  # the panel to the right of the board

# the board's own coordinates (the board file's x and y), scaled to WIDTH x HEIGHT
BOARD_WIDTH = 2070
BOARD_HEIGHT = 1410


def xy(loc: BoardLocation) -> tuple[int, int]:
    """Screen coordinates of a spot or crossing."""
    if loc.x is None or loc.y is None:
        raise ValueError(f"{loc.id} has no place on the board")
    return int(loc.x * (WIDTH / BOARD_WIDTH)), int(loc.y * (HEIGHT / BOARD_HEIGHT))
