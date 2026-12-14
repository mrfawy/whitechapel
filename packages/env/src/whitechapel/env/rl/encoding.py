"""Actions and observations of the RL env (doc/rl-review.md R2), by side: the
one place a side is looked up.

Actions point at board nodes; everything illegal is masked out.
  Jack   (3S + 2): normal(spot) | alley(spot) | coach(spot) | declare | don't declare
  Police (C + 2S): move(crossing) | search(spot) | arrest(spot)
with S spots (195) and C crossings (234), indexed by `JackLocation.idx` and
`PoliceLocation.idx`. Read and make action indices with each side's actions
(`encoding.jack`, `encoding.police`: rl/actions/), never by index arithmetic.

Observations are per-node feature tables plus global features, ready for a plain
network (flatten) or a graph network (one row per node), each side's its own
(rl/observations/): Jack sees only what a Jack player sees (B8); the police see
the public information and their belief, and `privileged` holds the hidden truth
for the police *critic* only (R5). Never feed it to the actor.

The action order, the column order and both privileged orders (agents/networks:
`flatten` sorts the privileged keys, `nodeInputs` takes them in PRIVILEGED_FIELDS'
order) are baked into every trained network's weights: never reorder them.
"""

from collections.abc import Collection

import numpy as np
from gymnasium import spaces

from whitechapel.core.observation_keys import ACTION_MASK, OBSERVATION
from whitechapel.env.commands.command import Command
from whitechapel.env.components.graph.graph_facade import GraphFacade
from whitechapel.env.engine import Engine
from whitechapel.env.rl.actions.jack_actions import JackActions
from whitechapel.env.rl.actions.police_actions import PoliceActions
from whitechapel.env.rl.actions.side_actions import SideActions
from whitechapel.env.rl.observations.board_features import BoardFeatures
from whitechapel.env.rl.observations.jack_observation import JackObservation
from whitechapel.env.rl.observations.police_observation import PoliceObservation
from whitechapel.env.rl.side import Side


class Encoding:
    """The board's actions and observations for both sides (the module's docstring)."""

    def __init__(self, graphFacade: GraphFacade):
        self.board = BoardFeatures(graphFacade)
        self.jack = JackActions(self.board.spotCount)
        self.police = PoliceActions(self.board.spotCount, self.board.crossingCount)
        self._observations = {Side.jack: JackObservation(self.board), Side.police: PoliceObservation(self.board)}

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

    # ---------- observations ----------

    def observe(self, side: Side, game: Engine) -> dict:
        """The side's observation of the game (the network's input), without the action mask."""
        return self._observations[side].observe(game)

    def observationSpace(self, side: Side) -> spaces.Dict:
        return spaces.Dict(
            {
                OBSERVATION: self._observations[side].space(),
                ACTION_MASK: spaces.Box(0, 1, (self.actions(side).size,), np.int8),
            }
        )
