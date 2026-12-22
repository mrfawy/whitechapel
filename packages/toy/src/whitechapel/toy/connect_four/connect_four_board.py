"""The grid's rules: 7 columns of 6 rows, a disc dropped into a column lands on
the lowest free row, and four in a row (across, up, or on either diagonal) wins."""

COLUMNS, ROWS = 7, 6
CELLS = COLUMNS * ROWS
IN_A_ROW = 4
DIRECTIONS = ((1, 0), (0, 1), (1, 1), (1, -1))  # (column, row) steps: across, up, the two diagonals


def cell(column: int, row: int) -> int:
    """A cell's index, row by row from the bottom."""
    return row * COLUMNS + column


def onBoard(column: int, row: int) -> bool:
    return 0 <= column < COLUMNS and 0 <= row < ROWS


def landingRow(heights: list[int], column: int) -> int | None:
    """The row a disc dropped into `column` lands on; None when it is full."""
    return heights[column] if heights[column] < ROWS else None


def fourInARow(grid: list[str | None], column: int, row: int) -> bool:
    """Whether the disc at (column, row) makes four in a row with its own colour."""
    owner = grid[cell(column, row)]
    return owner is not None and any(_line(grid, column, row, step) >= IN_A_ROW for step in DIRECTIONS)


def _line(grid: list[str | None], column: int, row: int, step: tuple[int, int]) -> int:
    """How many discs of (column, row)'s colour run through it along `step`, both ways."""
    owner = grid[cell(column, row)]
    count = 1
    for sign in (1, -1):
        c, r = column + sign * step[0], row + sign * step[1]
        while onBoard(c, r) and grid[cell(c, r)] == owner:
            count += 1
            c, r = c + sign * step[0], r + sign * step[1]
    return count
