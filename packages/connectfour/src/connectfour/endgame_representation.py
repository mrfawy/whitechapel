import numpy as np
from gymnasium import spaces

from connectfour.column_threats import COLUMNS, ROWS, threatCells
from connectfour.connect_four_env import SEATS
from connectfour.connect_four_view import ConnectFourView
from connectfour.tactics_representation import TacticsRepresentation
from thoth.core.representation_registry import ACTOR_REPRESENTATIONS

THREAT_CELLS = "threat-cells"  # the observation's part: every empty cell that completes a four, for either seat
NAME = "endgame"


@ACTOR_REPRESENTATIONS.register(SEATS[0], NAME)
@ACTOR_REPRESENTATIONS.register(SEATS[1], NAME)
class EndgameRepresentation(TacticsRepresentation):
    """The tactics representation and the board's threat cells
    (column_threats.threatCells): every empty cell, reachable now or not, where
    the seat's piece or the other's would make four. A game that runs out of
    safe drops is decided by whose threats sit where; a network that sees only
    the next drop of each column can't see them coming."""

    def observationSpace(self) -> spaces.Dict:
        parts = dict(super().observationSpace().spaces)
        parts[THREAT_CELLS] = spaces.Box(0, 1, (ROWS, COLUMNS, 2), dtype=np.int8)
        return spaces.Dict(parts)

    def observation(self, view: ConnectFourView) -> dict:
        return super().observation(view) | {THREAT_CELLS: threatCells(view.board)}
