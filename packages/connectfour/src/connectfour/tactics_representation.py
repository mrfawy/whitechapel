import numpy as np
from gymnasium import spaces

from connectfour.column_forks import allowsAFork, forks
from connectfour.column_threats import COLUMNS, landingRow
from connectfour.connect_four_env import SEATS
from connectfour.connect_four_view import ConnectFourView
from connectfour.threats_representation import ThreatsRepresentation
from thoth.core.representation_registry import ACTOR_REPRESENTATIONS

FORKS = "forks"  # the observation's part: each column's forks two moves ahead
FORK_KINDS = 2  # the seat's drop makes a fork; the seat's drop lets the other make one
NAME = "tactics"


@ACTOR_REPRESENTATIONS.register(SEATS[0], NAME)
@ACTOR_REPRESENTATIONS.register(SEATS[1], NAME)
class TacticsRepresentation(ThreatsRepresentation):
    """The threats representation and, per column, what a drop there does two
    moves ahead (column_forks.py): whether it leaves the seat two wins at once,
    and whether it lets the other make two with its reply. Read from the
    seat's board alone, as the threats are. A network that sees one move ahead
    lets forks through and misses its own; this spares it searching for them."""

    def observationSpace(self) -> spaces.Dict:
        parts = dict(super().observationSpace().spaces)
        parts[FORKS] = spaces.Box(0, 1, (FORK_KINDS, COLUMNS), dtype=np.int8)
        return spaces.Dict(parts)

    def observation(self, view: ConnectFourView) -> dict:
        return super().observation(view) | {FORKS: columnForks(view.board)}


def columnForks(board: np.ndarray) -> np.ndarray:
    """(2, 7) of 0 and 1: per column not full, the seat's drop there forks, and it allows the other a fork."""
    found = np.zeros((FORK_KINDS, COLUMNS), dtype=np.int8)
    for column in range(COLUMNS):
        if landingRow(board, column) is not None:
            found[:, column] = (forks(board, column), allowsAFork(board, column))
    return found
