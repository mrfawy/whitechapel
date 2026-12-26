"""The board's actions by side, and the features every observation reads: the
one place a side's actions are looked up.

Actions point at board nodes; everything illegal is masked out.
  Jack   (3S + 2): normal(spot) | alley(spot) | coach(spot) | declare | don't declare
  Police (C + 2S): move(crossing) | search(spot) | arrest(spot)
with S spots (195) and C crossings (234), indexed by `JackLocation.idx` and
`PoliceLocation.idx`. Read and make action indices with each side's actions
(`encoding.jack`, `encoding.police`: rl/actions/), never by index arithmetic.
They are the game's numbering, which bots, traces and the golden games use;
each side's observation is its representation's (env/rl/representations/).

The action order is baked into every trained network's weights: never reorder it.
"""

from collections.abc import Collection

import numpy as np
from gymnasium import spaces

from whitechapel.env.commands.command import Command
from whitechapel.env.components.graph.graph_facade import GraphFacade
from whitechapel.env.rl.actions.jack_actions import JackActions
from whitechapel.env.rl.actions.police_actions import PoliceActions
from whitechapel.env.rl.actions.side_actions import SideActions
from whitechapel.env.rl.observations.board_features import BoardFeatures
from whitechapel.env.rl.side import Side


class Encoding:
    """The board's actions for both sides, and its features (the module's docstring)."""

    def __init__(self, graphFacade: GraphFacade):
        self.board = BoardFeatures(graphFacade)
        self.jack = JackActions(self.board.spotCount)
        self.police = PoliceActions(self.board.spotCount, self.board.crossingCount)

    # ---------- actions ----------

    def actions(self, side: Side) -> SideActions:
        return self.jack if side == Side.jack else self.police

    def legalActions(self, side: Side, commands: list[Command]) -> dict[int, Command]:
        encode = self.actions(side).encode
        return {encode(c): c for c in commands}

    def mask(self, side: Side, legal: Collection[int]) -> np.ndarray:
        mask = np.zeros(self.actions(side).size, np.int8)
        mask[list(legal)] = 1
        return mask

    def actionSpace(self, side: Side) -> spaces.Discrete:
        return spaces.Discrete(self.actions(side).size)
