import numpy as np
from gymnasium import spaces

from thoth.core.actor_observation_critic import ActorObservationCritic
from thoth.core.representation_names import DEFAULT_REPRESENTATION
from thoth.core.representation_registry import ACTOR_REPRESENTATIONS, CRITIC_REPRESENTATIONS
from toychase.tictactoe_env import CELLS
from toychase.tictactoe_side import TicTacToeSide
from toychase.tictactoe_view import TicTacToeView

OWN, OTHER = 0, 1  # a cell's features


@ACTOR_REPRESENTATIONS.register(TicTacToeSide.cross, DEFAULT_REPRESENTATION)
@ACTOR_REPRESENTATIONS.register(TicTacToeSide.nought, DEFAULT_REPRESENTATION)
class TicTacToeRepresentation:
    """The toy tic-tac-toe's own observation, {"cells": (9, 2)}: a cell's
    features are the seat's own mark and the other's, so either seat sees the
    board alike; a mark per cell, in the game's numbering. Its critic reads
    the same (core/actor_observation_critic.py)."""

    reads: frozenset[str] = frozenset()

    def observationSpace(self) -> spaces.Dict:
        return spaces.Dict({"cells": spaces.Box(0, 1, (CELLS, 2), np.float32)})

    def actionCount(self) -> int:
        return CELLS

    def observation(self, view: TicTacToeView) -> dict:
        cells = np.zeros((CELLS, 2), np.float32)
        for cell, mark in enumerate(view.board):
            if mark is not None:
                cells[cell, OWN if mark == view.seat else OTHER] = 1
        return {"cells": cells}

    def actions(self, view: TicTacToeView, legal: list[int]) -> dict[int, int]:
        return {action: action for action in legal}


for seat in TicTacToeSide:
    CRITIC_REPRESENTATIONS.register(seat, DEFAULT_REPRESENTATION)(ActorObservationCritic)
