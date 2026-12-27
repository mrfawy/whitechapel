"""What each column holds one move ahead, read from a seat's board alone
(PettingZoo's planes: (6, 7, 2), row 0 the top, plane 0 the seat's own pieces,
plane 1 the other's): whether the seat wins by dropping there, whether the
other seat would, and whether the seat's drop there lets the other win on top
of it. The derived features a threats representation adds to the board."""

import numpy as np

ROWS, COLUMNS = 6, 7
IN_A_ROW = 4
DIRECTIONS = ((0, 1), (1, 0), (1, 1), (1, -1))
OWN, OTHER = 0, 1
OWN_WIN, OTHER_WIN, GIVES_A_WIN = 0, 1, 2  # the kinds of threat, their rows
THREAT_KINDS = 3


def landingRow(board: np.ndarray, column: int) -> int | None:
    """The row a piece dropped in `column` lands on; None when the column is full."""
    empty = np.flatnonzero(board[:, column].sum(axis=1) == 0)
    return int(empty[-1]) if empty.size else None


def runLength(pieces: np.ndarray, row: int, column: int, direction: tuple[int, int]) -> int:
    """How many of the plane's pieces run on from (row, column), not counting it, one way."""
    rowStep, columnStep = direction
    length = 0
    row, column = row + rowStep, column + columnStep
    while 0 <= row < ROWS and 0 <= column < COLUMNS and pieces[row, column]:
        length += 1
        row, column = row + rowStep, column + columnStep
    return length


def completesFour(pieces: np.ndarray, row: int, column: int) -> bool:
    """Whether a piece at (row, column) makes four in a row with the plane's pieces."""
    return any(
        runLength(pieces, row, column, (rowStep, columnStep))
        + runLength(pieces, row, column, (-rowStep, -columnStep))
        + 1
        >= IN_A_ROW
        for rowStep, columnStep in DIRECTIONS
    )


def givesAWinAbove(board: np.ndarray, row: int, column: int) -> bool:
    """Whether the seat's drop at (row, column) opens the cell above to the other's win."""
    if row == 0:
        return False
    return completesFour(board[:, :, OTHER], row - 1, column)


def columnThreats(board: np.ndarray) -> np.ndarray:
    """(3, 7) of 0 and 1: per column, the seat's win there now, the other's win
    there (a block), and a drop there that gives the other a win on top."""
    threats = np.zeros((THREAT_KINDS, COLUMNS), dtype=np.int8)
    for column in range(COLUMNS):
        row = landingRow(board, column)
        if row is None:
            continue
        threats[:, column] = (
            completesFour(board[:, :, OWN], row, column),
            completesFour(board[:, :, OTHER], row, column),
            givesAWinAbove(board, row, column),
        )
    return threats


def forcedColumns(threats: np.ndarray) -> list[int]:
    """The columns a seat one move ahead must play: its wins, else the other's wins to block."""
    for kind in (OWN_WIN, OTHER_WIN):
        found = [int(column) for column in np.flatnonzero(threats[kind])]
        if found:
            return found
    return []


def unforcedColumns(threats: np.ndarray, legal: list[int]) -> list[int]:
    """The legal columns whose drop hands the other no win on top."""
    return [column for column in legal if not threats[GIVES_A_WIN, column]]


def threatCells(board: np.ndarray) -> np.ndarray:
    """(6, 7, 2) of 0 and 1: every empty cell where a piece of the seat (plane 0)
    or of the other (plane 1) would make four in a row, reachable now or not;
    the threats that decide an endgame once every safe drop is gone."""
    cells = np.zeros((ROWS, COLUMNS, 2), dtype=np.int8)
    empty = board.sum(axis=2) == 0
    for row, column in zip(*np.nonzero(empty), strict=True):
        for plane in (OWN, OTHER):
            cells[row, column, plane] = completesFour(board[:, :, plane], int(row), int(column))
    return cells
