"""Connect Four as a turn-based PettingZoo (AEC) environment: a thin adapter of
PettingZoo's connect_four_v3 (its raw env, pettingzoo.classic.connect_four),
whose rules, board, observation, action mask and outcome it takes as they are.
TurnBasedEnv (core/turn_based_env.py) adds the bookkeeping every game of the
framework shares: each game's seed, the rewards by the run's settings, the
episode's end in the info.

Either seat sees the whole board, from its own point of view (`sideView`);
the observations are the game's own representation's, PettingZoo's
(connect_four_representation.py). Actions: a column
to drop a piece in; legal are the columns not full (PettingZoo's mask). Four in
a row wins; a full board without one is a draw. An illegal action raises
ValueError (PettingZoo's own env would assert). The game has no random part:
every game starts on the empty board, whatever its seed.
"""

from typing import Any

import numpy as np
from pettingzoo.classic.connect_four.connect_four import raw_env

from connectfour.connect_four_side import ConnectFourSide
from connectfour.connect_four_view import ConnectFourView
from thoth.core.episode_end import EpisodeEnd
from thoth.core.outcome_rewards import OutcomeRewards
from thoth.core.turn_based_env import TurnBasedEnv

BOARD = "board"  # the observation's part: PettingZoo's two planes
SEATS = (ConnectFourSide.red, ConnectFourSide.yellow)  # in PettingZoo's order of agents
PETTINGZOO_BOARD = "observation"  # the part of PettingZoo's observation that holds the board
PETTINGZOO_MASK = "action_mask"  # and the part that holds the legal columns
ROWS, COLUMNS = 6, 7  # PettingZoo's board, its rows from the top
EMPTY = 0  # an empty cell of PettingZoo's board


class ConnectFourEnv(TurnBasedEnv[ConnectFourSide]):
    metadata = {**TurnBasedEnv.metadata, "name": "connect_four_v3"}

    def __init__(self, rewards: OutcomeRewards | None = None):
        super().__init__(SEATS, rewards or OutcomeRewards())
        self.pettingZoo = raw_env()
        self.scratch = raw_env()  # where PettingZoo checks a tried move (winningColumns)
        self.scratch.reset()
        self.agentOf = dict(zip(SEATS, self.pettingZoo.possible_agents, strict=True))

    # ---------- the rules: PettingZoo's ----------

    def newGame(self, seed: int) -> None:
        self.pettingZoo.reset(seed=seed)

    def sideToMove(self) -> ConnectFourSide:
        return SEATS[self.pettingZoo.possible_agents.index(self.pettingZoo.agent_selection)]

    def legalActions(self) -> list[int]:
        """The columns not full, from PettingZoo's action mask."""
        mask = self.pettingZoo.observe(self.pettingZoo.agent_selection)[PETTINGZOO_MASK]
        return [int(column) for column in np.flatnonzero(mask)]

    def apply(self, action: int) -> None:
        if action not in self.legalActions():
            raise ValueError(f"illegal action {action}: column {action} is full or isn't one")
        self.pettingZoo.step(action)

    def ended(self) -> tuple[EpisodeEnd, dict[str, Any]] | None:
        """Over once PettingZoo terminates the game: won by the seat it rewards, or else drawn."""
        if not all(self.pettingZoo.terminations.values()):
            return None
        winners = [seat for seat in SEATS if self.pettingZoo.rewards[self.agentOf[seat]] > 0]
        return EpisodeEnd(winners[0] if winners else None), {}

    def sideView(self, side: ConnectFourSide) -> ConnectFourView:
        """Either seat sees the whole board, from its own point of view."""
        return ConnectFourView(self.pettingZoo.observe(self.agentOf[side])[PETTINGZOO_BOARD])

    # ---------- what the bots and the viewer ask ----------

    def cells(self) -> list[int]:
        """The board as PettingZoo keeps it: 42 cells, row by row from the top,
        0 empty, 1 red's, 2 yellow's (what its renderer draws)."""
        return list(self.pettingZoo.board)

    def winningColumns(self, seat: ConnectFourSide) -> list[int]:
        """The legal columns where `seat`'s piece would make four in a row now,
        by PettingZoo's own rules: the piece dropped on a copy of this board, and
        PettingZoo's check of four in a row asked for `seat`."""
        return [column for column in self.legalActions() if self._wins(seat, column)]

    def _wins(self, seat: ConnectFourSide, column: int) -> bool:
        # Not by stepping a scratch game and reading its rewards: after its reset,
        # PettingZoo's next agent is always yellow, so a yellow win would be paid
        # +1 and -1 at once and never show.
        board = self.cells()
        lowest = max(row for row in range(ROWS) if board[row * COLUMNS + column] == EMPTY)
        board[lowest * COLUMNS + column] = SEATS.index(seat) + 1  # PettingZoo's piece of the seat
        self.scratch.board = board
        self.scratch.agent_selection = self.agentOf[seat]
        return bool(self.scratch.check_for_winner())
