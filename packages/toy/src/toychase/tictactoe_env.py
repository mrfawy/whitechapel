"""The toy tic-tac-toe as a turn-based PettingZoo (AEC) environment, crosses first.

Observations: {OBSERVATION: {"cells": (9, 2)}, ACTION_MASK: (9,)}: a cell's
features are the mover's own mark and the other's, so either seat sees the
board alike. Actions: one per cell, mark it; legal are the empty ones. A line
of three wins; a full board without one is a draw. The PettingZoo bookkeeping
and the rewards are TurnBasedEnv's (core/turn_based_env.py).
"""

from typing import Any

import numpy as np
from gymnasium import spaces

from thoth.core.episode_end import EpisodeEnd
from thoth.core.observation_keys import ACTION_MASK, OBSERVATION
from thoth.core.outcome_rewards import OutcomeRewards
from thoth.core.turn_based_env import TurnBasedEnv
from toychase.tictactoe_side import TicTacToeSide

CELLS = 9
LINES = ((0, 1, 2), (3, 4, 5), (6, 7, 8), (0, 3, 6), (1, 4, 7), (2, 5, 8), (0, 4, 8), (2, 4, 6))
OWN, OTHER = 0, 1  # a cell's features


class TicTacToeEnv(TurnBasedEnv[TicTacToeSide]):
    metadata = {**TurnBasedEnv.metadata, "name": "toy_tictactoe_v0"}

    def __init__(self, rewards: OutcomeRewards | None = None):
        super().__init__((TicTacToeSide.cross, TicTacToeSide.nought), rewards or OutcomeRewards())
        self.board: list[TicTacToeSide | None] = [None] * CELLS
        observation = spaces.Dict({"cells": spaces.Box(0, 1, (CELLS, 2), np.float32)})
        self._observationSpace = spaces.Dict(
            {OBSERVATION: observation, ACTION_MASK: spaces.Box(0, 1, (CELLS,), np.int8)}
        )
        self._actionSpace = spaces.Discrete(CELLS)

    def observation_space(self, agent: TicTacToeSide) -> spaces.Dict:
        return self._observationSpace

    def action_space(self, agent: TicTacToeSide) -> spaces.Discrete:
        return self._actionSpace

    def newGame(self, seed: int) -> None:
        """An empty board: every game starts alike, whatever its seed."""
        self.board = [None] * CELLS

    def sideToMove(self) -> TicTacToeSide:
        marked = sum(cell is not None for cell in self.board)
        return TicTacToeSide.cross if marked % 2 == 0 else TicTacToeSide.nought

    def legalActions(self) -> list[int]:
        return [cell for cell in range(CELLS) if self.board[cell] is None]

    def apply(self, action: int) -> None:
        if action not in self.legalActions():
            raise ValueError(f"illegal action {action}: cell {action} isn't empty")
        self.board[action] = self.sideToMove()

    def ended(self) -> tuple[EpisodeEnd, dict[str, Any]] | None:
        winner = self.lineOwner()
        if winner is not None:
            return EpisodeEnd(winner), {}
        if all(cell is not None for cell in self.board):
            return EpisodeEnd(None), {}  # a full board without a line: a draw
        return None

    def lineOwner(self) -> TicTacToeSide | None:
        """The seat with three in a line; None while nobody has."""
        for line in LINES:
            marks = {self.board[cell] for cell in line}
            if len(marks) == 1 and None not in marks:
                return marks.pop()
        return None

    def observation(self, side: TicTacToeSide) -> dict:
        cells = np.zeros((CELLS, 2), np.float32)
        for cell, mark in enumerate(self.board):
            if mark is not None:
                cells[cell, OWN if mark == side else OTHER] = 1
        return {"cells": cells}

    def mask(self, side: TicTacToeSide, legal: list[int]) -> np.ndarray:
        mask = np.zeros(CELLS, np.int8)
        mask[legal] = 1
        return mask
