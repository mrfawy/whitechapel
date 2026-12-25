"""Rows of text in aligned columns, for the `traces` command's plain-text
output: a column of numbers (every cell but its first, the header) is
aligned on the right, its header too, and any other on the left."""

import re
from collections.abc import Sequence

GAP = "  "  # between two columns
NUMBER = re.compile(r"-?[\d,]+(\.\d+)?")  # a count with thousands separators, a seed, a step, a share


def aligned(rows: Sequence[Sequence[str]]) -> list[str]:
    """The rows as lines, each column as wide as its widest cell."""
    if not rows:
        return []
    columns = list(zip(*rows, strict=True))
    widths = [max(len(cell) for cell in column) for column in columns]
    numeric = [_numeric(column[1:]) for column in columns]
    return [_line(row, widths, numeric) for row in rows]


def count(number: int) -> str:
    """A number with thousands separators."""
    return f"{number:,}"


def _numeric(cells: Sequence[str]) -> bool:
    return bool(cells) and all(NUMBER.fullmatch(cell) for cell in cells)


def _line(row: Sequence[str], widths: Sequence[int], numeric: Sequence[bool]) -> str:
    cells = [_cell(cell, width, right=right) for cell, width, right in zip(row, widths, numeric, strict=True)]
    return GAP.join(cells).rstrip()


def _cell(cell: str, width: int, *, right: bool) -> str:
    return cell.rjust(width) if right else cell.ljust(width)
