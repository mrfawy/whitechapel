"""Connect Four as a turn-based PettingZoo (AEC) environment: a thin adapter of
PettingZoo's connect_four_v3 (its raw env, pettingzoo.classic.connect_four),
whose rules, board, observation, action mask and outcome it takes as they are.
TurnBasedEnv (core/turn_based_env.py) adds the bookkeeping every game of the
framework shares: each game's seed, the rewards by the run's settings, the
episode's end in the info.

Observations: {OBSERVATION: {"board": (6, 7, 2)}, ACTION_MASK: (7,)}: the
board as PettingZoo gives it, from the mover's point of view (plane 0 its own
pieces, plane 1 the other's), so either seat sees it alike. Actions: a column
to drop a piece in; legal are the columns not full (PettingZoo's mask). Four in
a row wins; a full board without one is a draw. An illegal action raises
ValueError (PettingZoo's own env would assert). The game has no random part:
every game starts on the empty board, whatever its seed.
"""

from typing import Any

import numpy as np
from gymnasium import spaces
from pettingzoo.classic.connect_four.connect_four import raw_env

from connectfour.connect_four_side import ConnectFourSide
from thoth.core.episode_end import EpisodeEnd
from thoth.core.observation_keys import ACTION_MASK, OBSERVATION
from thoth.core.outcome_rewards import OutcomeRewards
from thoth.core.turn_based_env import TurnBasedEnv

BOARD = "board"  # the observation's part: PettingZoo's two planes
SEATS = (ConnectFourSide.red, ConnectFourSide.yellow)  # in PettingZoo's order of agents
PETTINGZOO_BOARD = "observation"  # the part of PettingZoo's observation that holds the board
PETTINGZOO_MASK = "action_mask"  # and the part that holds the legal columns


class ConnectFourEnv(TurnBasedEnv[ConnectFourSide]):
    metadata = {**TurnBasedEnv.metadata, "name": "connect_four_v3"}

    def __init__(self, rewards: OutcomeRewards | None = None):
        super().__init__(SEATS, rewards or OutcomeRewards())
        self.pettingZoo = raw_env()
        self.scratch = raw_env()  # where a move is tried (winningColumns)
        self.agentOf = dict(zip(SEATS, self.pettingZoo.possible_agents, strict=True))
        first = self.pettingZoo.possible_agents[0]
        played, actions = self.pettingZoo.observation_space(first), self.pettingZoo.action_space(first)
        if not isinstance(played, spaces.Dict) or not isinstance(actions, spaces.Discrete):
            raise TypeError("PettingZoo's Connect Four was expected to have dict observations and discrete actions")
        self._observationSpace = spaces.Dict(
            {OBSERVATION: spaces.Dict({BOARD: played[PETTINGZOO_BOARD]}), ACTION_MASK: played[PETTINGZOO_MASK]}
        )
        self._actionSpace = actions

    def observation_space(self, agent: ConnectFourSide) -> spaces.Dict:
        return self._observationSpace

    def action_space(self, agent: ConnectFourSide) -> spaces.Discrete:
        return self._actionSpace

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

    def observation(self, side: ConnectFourSide) -> dict:
        return {BOARD: self.pettingZoo.observe(self.agentOf[side])[PETTINGZOO_BOARD]}

    def mask(self, side: ConnectFourSide, legal: list[int]) -> np.ndarray:
        mask = np.zeros(self._actionSpace.n, np.int8)
        mask[legal] = 1
        return mask

    # ---------- what the bots and the viewer ask ----------

    def cells(self) -> list[int]:
        """The board as PettingZoo keeps it: 42 cells, row by row from the top,
        0 empty, 1 red's, 2 yellow's (what its renderer draws)."""
        return list(self.pettingZoo.board)

    def winningColumns(self, seat: ConnectFourSide) -> list[int]:
        """The legal columns where `seat`'s piece would make four in a row now,
        by PettingZoo's own rules: the move tried on a scratch game of this board."""
        return [column for column in self.legalActions() if self._wins(seat, column)]

    def _wins(self, seat: ConnectFourSide, column: int) -> bool:
        scratch = self.scratch
        scratch.reset()
        scratch.board = self.cells()
        scratch.agent_selection = self.agentOf[seat]
        scratch.step(column)
        return scratch.rewards[self.agentOf[seat]] > 0
