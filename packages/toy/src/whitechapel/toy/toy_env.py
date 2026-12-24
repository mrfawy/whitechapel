"""The toy game as a turn-based PettingZoo (AEC) environment, the runner first.

Observations: {OBSERVATION: {"cells": (nodes, 4), "globals": (2,)[, PRIVILEGED]},
ACTION_MASK: (nodes,)} (core/observation_keys.py). A cell's features: the side's own piece, the other
side's, home (the runner's observation only), the runner's trail (the
chaser's only). The globals: the share of the rounds left, and the episode's
length as a share of the full game's. The chaser's observation also has the
privileged part, {"home": (nodes,)}, for its critic.

Actions: one per node, move there; legal are the neighbours and staying, and
the runner may not step onto the chaser. An illegal action raises ValueError.
The PettingZoo bookkeeping and the rewards are TurnBasedEnv's
(core/turn_based_env.py): this module says the rules.

trail: the env keeps the runner's last nodes only when someone reads them (the
chaser's observation, the tracker bot); without it the chaser's observation
raises, as an optional part that isn't running must.
"""

import random
from typing import Any

import numpy as np
from gymnasium import spaces

from whitechapel.core.episode_end import EpisodeEnd
from whitechapel.core.observation_keys import ACTION_MASK, OBSERVATION, PRIVILEGED
from whitechapel.core.turn_based_env import TurnBasedEnv
from whitechapel.toy.cell_feature import CellFeature
from whitechapel.toy.toy_board import DISTANCES, HOMES, LONGEST, NODES, ROUNDS, neighbours
from whitechapel.toy.toy_rewards import HOME, NO_SHAPING, PURSUIT, ToyRewards
from whitechapel.toy.toy_side import ToySide

TRAIL = "trail"  # the optional part: the runner's last nodes
TRAIL_LENGTH = 3
FEATURES = len(CellFeature)
CATCH = "catch"  # the share of games the chaser ends by landing on the runner


class ToyEnv(TurnBasedEnv[ToySide]):
    metadata = {**TurnBasedEnv.metadata, "name": "toy_chase_v0"}

    def __init__(self, rounds: int = ROUNDS["full"], *, trail: bool = False, rewards: ToyRewards | None = None):
        self.rewardConfig = rewards or ToyRewards()
        super().__init__((ToySide.runner, ToySide.chaser), self.rewardConfig)
        self.rounds = rounds
        self.keepsTrail = trail
        self._observationSpaces = {side: self._observationSpace(side) for side in self.possible_agents}
        self._actionSpace = spaces.Discrete(NODES)
        self.positions: dict[ToySide, int] = {}
        self.home = HOMES[0]
        self.round = 0
        self.trail: list[int] = []  # newest first
        self.toMove = ToySide.runner

    def observation_space(self, agent: ToySide) -> spaces.Dict:
        return self._observationSpaces[agent]

    def action_space(self, agent: ToySide) -> spaces.Discrete:
        return self._actionSpace

    # ---------- the rules (TurnBasedEnv) ----------

    def newGame(self, seed: int | None) -> None:
        rng = random.Random(seed)
        self.home = rng.choice(HOMES)
        runner = rng.choice([node for node in range(NODES) if node != self.home])
        chaser = rng.choice([node for node in range(NODES) if node != self.home and DISTANCES[runner][node] >= 2])
        self.positions = {ToySide.runner: runner, ToySide.chaser: chaser}
        self.round = 0
        self.trail = []
        self.toMove = ToySide.runner

    def sideToMove(self) -> ToySide:
        """The runner moves first, then the chaser, each round."""
        return self.toMove

    def legalActions(self) -> list[int]:
        """The moves of the side whose turn it is: its neighbours and staying."""
        side = self.toMove
        here = self.positions[side]
        blocked = self.positions[ToySide.chaser] if side == ToySide.runner else None
        return sorted(node for node in {here, *neighbours(here)} if node != blocked)

    def apply(self, action: int) -> None:
        side = self.toMove
        if action not in self.legalActions():
            raise ValueError(f"illegal action {action} for the {side.value}")
        if side == ToySide.runner and self.keepsTrail:
            self.trail = [self.positions[side], *self.trail][:TRAIL_LENGTH]
        self.positions[side] = action
        if side == ToySide.chaser:
            self.round += 1
        self.toMove = side.opponent

    def ended(self) -> tuple[EpisodeEnd, dict[str, Any]] | None:
        runner, chaser = self.positions[ToySide.runner], self.positions[ToySide.chaser]
        if runner == self.home:
            return EpisodeEnd(ToySide.runner), {"caught": False}
        if chaser == runner:
            return EpisodeEnd(ToySide.chaser, frozenset({CATCH})), {"caught": True}
        if self.round == self.rounds:  # the runner ran out of rounds
            return EpisodeEnd(ToySide.chaser), {"caught": False}
        return None

    def observation(self, side: ToySide) -> dict:
        cells = np.zeros((NODES, FEATURES), np.float32)
        cells[self.positions[side], CellFeature.own] = 1
        cells[self.positions[side.opponent], CellFeature.other] = 1
        observation: dict = {"cells": cells, "globals": self._globals()}
        if side == ToySide.runner:
            cells[self.home, CellFeature.home] = 1
        else:
            for age, node in enumerate(self.trailNodes()):
                cells[node, CellFeature.trail] = 1 - age / TRAIL_LENGTH
            home = np.zeros(NODES, np.float32)
            home[self.home] = 1
            observation[PRIVILEGED] = {"home": home}
        return observation

    def mask(self, side: ToySide, legal: list[int]) -> np.ndarray:
        mask = np.zeros(NODES, np.int8)
        mask[legal] = 1
        return mask

    def potential(self, side: ToySide) -> float:
        """The side's shaping by its shaper (ToyRewards): minus its distance to
        what the shaper aims it at (the runner's home, the chaser's runner) over
        the longest path; none: no shaping."""
        target = self._shapingTargets()[self.rewardConfig.shaper(side)]
        if target is None:
            return 0.0
        return -DISTANCES[self.positions[side]][target] / LONGEST

    def _shapingTargets(self) -> dict[str, int | None]:
        """Where each shaper aims its side, by name (None: nowhere, no shaping)."""
        return {NO_SHAPING: None, HOME: self.home, PURSUIT: self.positions[ToySide.runner]}

    # ---------- the optional part ----------

    def trailNodes(self) -> list[int]:
        """The runner's last nodes, newest first; only when the env keeps them."""
        if not self.keepsTrail:
            raise RuntimeError("the env keeps no trail: make it with the trail on")
        return list(self.trail)

    def _globals(self) -> np.ndarray:
        return np.array([(self.rounds - self.round) / self.rounds, self.rounds / ROUNDS["full"]], np.float32)

    @staticmethod
    def _observationSpace(side: ToySide) -> spaces.Dict:
        parts: dict[str, spaces.Space] = {
            "cells": spaces.Box(0, 1, (NODES, FEATURES), np.float32),
            "globals": spaces.Box(0, 1, (2,), np.float32),
        }
        if side == ToySide.chaser:
            parts[PRIVILEGED] = spaces.Dict({"home": spaces.Box(0, 1, (NODES,), np.float32)})
        return spaces.Dict({OBSERVATION: spaces.Dict(parts), ACTION_MASK: spaces.Box(0, 1, (NODES,), np.int8)})
