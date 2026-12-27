import numpy as np
from gymnasium import spaces

from connectfour.column_threats import COLUMNS, THREAT_KINDS, columnThreats
from connectfour.connect_four_env import BOARD, SEATS
from connectfour.connect_four_representation import ConnectFourRepresentation, boardSpace
from connectfour.connect_four_view import ConnectFourView
from thoth.core.representation_registry import ACTOR_REPRESENTATIONS

THREATS = "threats"  # the observation's part: each column's threats one move ahead
NAME = "threats"


@ACTOR_REPRESENTATIONS.register(SEATS[0], NAME)
@ACTOR_REPRESENTATIONS.register(SEATS[1], NAME)
class ThreatsRepresentation(ConnectFourRepresentation):
    """The board and, per column, what a drop there does one move ahead
    (column_threats.py): the seat's own win, the other's win to block, and a
    drop that hands the other a win on top. All of it is read from the seat's
    board, so it knows nothing the seat can't see; it spares a small network
    finding fours itself. The game's default critic reads it as it is."""

    def observationSpace(self) -> spaces.Dict:
        return spaces.Dict({BOARD: boardSpace(), THREATS: spaces.Box(0, 1, (THREAT_KINDS, COLUMNS), dtype=np.int8)})

    def observation(self, view: ConnectFourView) -> dict:
        return {BOARD: view.board, THREATS: columnThreats(view.board)}
