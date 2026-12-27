"""A few moves of search from a seat's board alone: negamax with alpha-beta
pruning, the side to move always the board's seat (plane 0), the board flipped
after each drop. A win now scores WIN, sooner wins higher; a full board is a
draw (0); at the horizon a position scores its threat cells (column_threats.py):
the seat's minus the other's, the cells nearest the bottom counting most, as
they come into play first."""

import numpy as np

from connectfour.board_moves import dropped, flipped
from connectfour.column_threats import COLUMNS, OTHER, OTHER_WIN, OWN, OWN_WIN, ROWS, columnThreats, threatCells

WIN = 1_000  # a won position's score, above any horizon score
CENTRE_FIRST = (3, 2, 4, 1, 5, 0, 6)  # the order drops are tried in: central columns prune most
ROW_WEIGHTS = np.arange(1, ROWS + 1, dtype=np.int64)[:, None]  # row 0 (the top) weighs 1, the bottom row 6


def horizon(board: np.ndarray) -> int:
    """A position's score where the search stops: its threat cells, the seat's minus the other's, by row."""
    cells = threatCells(board).astype(np.int64)
    return int((ROW_WEIGHTS * (cells[:, :, OWN] - cells[:, :, OTHER])).sum())


def candidates(board: np.ndarray, threats: np.ndarray) -> list[int]:
    """The drops worth searching, centre first: the other's win to block, when it has one; else every legal one."""
    blocks = [column for column in CENTRE_FIRST if threats[OTHER_WIN, column]]
    return blocks or [column for column in CENTRE_FIRST if board[0, column].sum() == 0]


def score(board: np.ndarray, depth: int, alpha: int, beta: int) -> int:
    """The board's value for its seat, searched `depth` drops deep."""
    threats = columnThreats(board)
    if threats[OWN_WIN].any():
        return WIN + depth
    moves = candidates(board, threats)
    if not moves:
        return 0
    if depth == 0:
        return horizon(board)
    best = -WIN - depth
    for column in moves:
        after = dropped(board, column)
        if after is None:
            continue
        best = max(best, -score(flipped(after), depth - 1, -beta, -alpha))
        alpha = max(alpha, best)
        if alpha >= beta:
            break
    return best


def columnScores(board: np.ndarray, depth: int) -> dict[int, int]:
    """Each legal drop's value for the board's seat: a win at once scores
    highest, any other drop is searched `depth` drops deep after it."""
    wins = columnThreats(board)[OWN_WIN]
    scores: dict[int, int] = {}
    for column in range(COLUMNS):
        after = dropped(board, column)
        if after is None:
            continue
        won = bool(wins[column])
        scores[column] = WIN + depth + 1 if won else -score(flipped(after), depth, -WIN - depth - 1, WIN + depth + 1)
    return scores
