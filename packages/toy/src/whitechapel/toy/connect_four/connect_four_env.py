"""Connect Four as a turn-based PettingZoo (AEC) environment, red first.

Observations, the same for either seat, from the mover's point of view:
{OBSERVATION: {"cells": (42, 2), "columns": (7, 1), "globals": (2,)},
ACTION_MASK: (7,)}. A cell's features: the side's own disc, the other's. A
column's: how full it is. The globals: the share of the cells filled, and
whether the side moved first (its seat). Actions: one per column, drop a disc
there; legal are the columns not full. An illegal action raises ValueError.
"""

from typing import Any

import numpy as np
from gymnasium import spaces

from whitechapel.core.episode_end import EpisodeEnd
from whitechapel.core.observation_keys import ACTION_MASK, OBSERVATION
from whitechapel.core.turn_based_env import TurnBasedEnv
from whitechapel.toy.connect_four.connect_four_board import CELLS, COLUMNS, ROWS, cell, fourInARow, landingRow
from whitechapel.toy.connect_four.connect_four_rewards import ConnectFourRewards
from whitechapel.toy.connect_four.connect_four_seat import ConnectFourSeat

SEATS = (ConnectFourSeat.red, ConnectFourSeat.yellow)


class ConnectFourEnv(TurnBasedEnv[ConnectFourSeat]):
    metadata = {**TurnBasedEnv.metadata, "name": "connect_four_v0"}

    def __init__(self, rewards: ConnectFourRewards | None = None):
        super().__init__(SEATS, rewards or ConnectFourRewards())
        self._observationSpace = spaces.Dict(
            {
                OBSERVATION: spaces.Dict(
                    {
                        "cells": spaces.Box(0, 1, (CELLS, 2), np.float32),
                        "columns": spaces.Box(0, 1, (COLUMNS, 1), np.float32),
                        "globals": spaces.Box(0, 1, (2,), np.float32),
                    }
                ),
                ACTION_MASK: spaces.Box(0, 1, (COLUMNS,), np.int8),
            }
        )
        self._actionSpace = spaces.Discrete(COLUMNS)
        self.grid: list[str | None] = [None] * CELLS
        self.heights = [0] * COLUMNS
        self.toMove = ConnectFourSeat.red
        self.lastDisc: tuple[int, int] | None = None  # the last disc: (column, row)

    def observation_space(self, agent: ConnectFourSeat) -> spaces.Dict:
        return self._observationSpace

    def action_space(self, agent: ConnectFourSeat) -> spaces.Discrete:
        return self._actionSpace

    # ---------- the rules (TurnBasedEnv) ----------

    def newGame(self, seed: int | None) -> None:
        self.grid = [None] * CELLS
        self.heights = [0] * COLUMNS
        self.toMove = ConnectFourSeat.red
        self.lastDisc = None

    def sideToMove(self) -> ConnectFourSeat:
        return self.toMove

    def legalActions(self) -> list[int]:
        return [column for column in range(COLUMNS) if landingRow(self.heights, column) is not None]

    def apply(self, action: int) -> None:
        row = landingRow(self.heights, action) if 0 <= action < COLUMNS else None
        if row is None:
            raise ValueError(f"illegal action {action} for {self.toMove.value}: that column is full or missing")
        self.grid[cell(action, row)] = self.toMove.value
        self.heights[action] += 1
        self.lastDisc = (action, row)
        self.toMove = self.toMove.opponent

    def ended(self) -> tuple[EpisodeEnd, dict[str, Any]] | None:
        if self.lastDisc is not None and fourInARow(self.grid, *self.lastDisc):
            return EpisodeEnd(self.toMove.opponent), {}  # the side that just moved
        if all(height == ROWS for height in self.heights):
            return EpisodeEnd(None), {}  # a full board: a draw
        return None

    def observation(self, side: ConnectFourSeat) -> dict:
        cells = np.zeros((CELLS, 2), np.float32)
        for index, owner in enumerate(self.grid):
            if owner is not None:
                cells[index, 0 if owner == side.value else 1] = 1
        columns = np.array([[height / ROWS] for height in self.heights], np.float32)
        filled = sum(self.heights) / CELLS
        first = 1.0 if side == ConnectFourSeat.red else 0.0
        return {"cells": cells, "columns": columns, "globals": np.array([filled, first], np.float32)}

    def mask(self, side: ConnectFourSeat, legal: list[int]) -> np.ndarray:
        mask = np.zeros(COLUMNS, np.int8)
        mask[legal] = 1
        return mask

    def potential(self, side: ConnectFourSeat) -> float:
        """No shaping: the outcome alone."""
        return 0.0
