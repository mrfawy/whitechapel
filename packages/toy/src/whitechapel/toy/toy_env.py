"""The toy game as a turn-based PettingZoo (AEC) environment, the runner first.

Observations: {"observation": {"cells": (nodes, 4), "globals": (2,)[, "privileged"]},
"action_mask": (nodes,)}. A cell's features: the side's own piece, the other
side's, home (the runner's observation only), the runner's trail (the
chaser's only). The globals: the share of the rounds left, and the episode's
length as a share of the full game's. The chaser's observation also has the
privileged part, {"home": (nodes,)}, for its critic.

Actions: one per node, move there; legal are the neighbours and staying, and
the runner may not step onto the chaser. An illegal action raises ValueError.

trail: the env keeps the runner's last nodes only when someone reads them (the
chaser's observation, the tracker bot); without it the chaser's observation
raises, as an optional part that isn't running must.
"""

import random

import numpy as np
from gymnasium import spaces
from pettingzoo import AECEnv

from whitechapel.toy.toy_board import DISTANCES, HOMES, LONGEST, NODES, ROUNDS, neighbours
from whitechapel.toy.toy_rewards import ToyRewards
from whitechapel.toy.toy_side import ToySide

TRAIL = "trail"  # the optional part: the runner's last nodes
TRAIL_LENGTH = 3
FEATURES = 4


class ToyEnv(AECEnv):
    metadata = {"name": "toy_chase_v0", "render_modes": [], "is_parallelizable": False}

    def __init__(self, rounds: int = ROUNDS["full"], trail: bool = False, rewards: ToyRewards | None = None):
        super().__init__()
        self.render_mode = None
        self.rounds = rounds
        self.keepsTrail = trail
        self.rewardSettings = rewards or ToyRewards()
        self.possible_agents = [ToySide.runner, ToySide.chaser]
        self._observationSpaces = {side: self._observationSpace(side) for side in self.possible_agents}
        self._actionSpace = spaces.Discrete(NODES)
        self.positions: dict[ToySide, int] = {}
        self.home = HOMES[0]
        self.round = 0
        self.trail: list[int] = []  # newest first
        self.lastPotential: float | None = None  # the runner's potential at its last decision

    def observation_space(self, agent: ToySide) -> spaces.Dict:
        return self._observationSpaces[agent]

    def action_space(self, agent: ToySide) -> spaces.Discrete:
        return self._actionSpace

    def reset(self, seed: int | None = None, options: dict | None = None):
        rng = random.Random(seed)
        self.home = rng.choice(HOMES)
        runner = rng.choice([node for node in range(NODES) if node != self.home])
        chaser = rng.choice([node for node in range(NODES) if node != self.home and DISTANCES[runner][node] >= 2])
        self.positions = {ToySide.runner: runner, ToySide.chaser: chaser}
        self.round = 0
        self.trail = []
        self.lastPotential = None
        self.agents = self.possible_agents[:]
        self.rewards = dict.fromkeys(self.agents, 0.0)
        self._cumulative_rewards = dict.fromkeys(self.agents, 0.0)
        self.terminations = dict.fromkeys(self.agents, False)
        self.truncations = dict.fromkeys(self.agents, False)
        self.infos = {side: {} for side in self.agents}
        self.agent_selection = ToySide.runner

    def legalActions(self) -> list[int]:
        """The moves of the side whose turn it is: its neighbours and staying."""
        side = self.agent_selection
        here = self.positions[side]
        blocked = self.positions[ToySide.chaser] if side == ToySide.runner else None
        return sorted(node for node in {here, *neighbours(here)} if node != blocked)

    def trailNodes(self) -> list[int]:
        """The runner's last nodes, newest first; only when the env keeps them."""
        if not self.keepsTrail:
            raise RuntimeError("the env keeps no trail: make it with the trail on")
        return list(self.trail)

    def observe(self, agent: ToySide):
        side = ToySide(agent)
        cells = np.zeros((NODES, FEATURES), np.float32)
        cells[self.positions[side], 0] = 1
        cells[self.positions[side.opponent], 1] = 1
        observation: dict = {"cells": cells, "globals": self._globals()}
        if side == ToySide.runner:
            cells[self.home, 2] = 1
        else:
            for age, node in enumerate(self.trailNodes()):
                cells[node, 3] = 1 - age / TRAIL_LENGTH
            home = np.zeros(NODES, np.float32)
            home[self.home] = 1
            observation["privileged"] = {"home": home}
        mask = np.zeros(NODES, np.int8)
        if side == self.agent_selection and not self.terminations[side]:
            mask[self.legalActions()] = 1
        return {"observation": observation, "action_mask": mask}

    def step(self, action):
        side = self.agent_selection
        if self.terminations[side] or self.truncations[side]:
            self._was_dead_step(action)
            return
        self._cumulative_rewards[side] = 0.0
        move = int(action)
        if move not in self.legalActions():
            raise ValueError(f"illegal action {move} for the {side.value}")
        if side == ToySide.runner:
            self.lastPotential = self._potential()
            if self.keepsTrail:
                self.trail = [self.positions[side], *self.trail][:TRAIL_LENGTH]
        self.positions[side] = move
        self._clear_rewards()
        self.infos = {s: {} for s in self.agents}
        if side == ToySide.runner and move == self.home:
            self._finish(ToySide.runner, caught=False)
        elif side == ToySide.chaser and move == self.positions[ToySide.runner]:
            self._finish(ToySide.chaser, caught=True)
        elif side == ToySide.chaser and self.round + 1 == self.rounds:
            self.round += 1
            self._finish(ToySide.chaser, caught=False)  # the runner ran out of rounds
        else:
            if side == ToySide.chaser:
                self.round += 1
                self._shape(self.rewardSettings.gamma(ToySide.runner) * self._potential())
            self.agent_selection = side.opponent
        self._accumulate_rewards()

    def render(self) -> None:
        """Nothing to draw."""

    def close(self):
        """Nothing to release."""

    def _finish(self, winner: ToySide, caught: bool):
        for side in self.agents:
            outcome = self.rewardSettings.outcome * (1.0 if side == winner else -1.0)
            self.rewards[side] = outcome
            self.infos[side] = {"winner": winner, "caught": caught, "outcome_reward": outcome}
            self.terminations[side] = True
        self._shape(0.0)  # the potential is 0 at the end

    def _shape(self, potentialNow: float):
        """Potential-based shaping between the runner's consecutive decisions."""
        if self.lastPotential is not None:
            self.rewards[ToySide.runner] += potentialNow - self.lastPotential

    def _potential(self) -> float:
        distance = DISTANCES[self.positions[ToySide.runner]][self.home]
        return -self.rewardSettings.runnerDistance * distance / LONGEST

    def _globals(self) -> np.ndarray:
        return np.array([(self.rounds - self.round) / self.rounds, self.rounds / ROUNDS["full"]], np.float32)

    @staticmethod
    def _observationSpace(side: ToySide) -> spaces.Dict:
        parts: dict[str, spaces.Space] = {
            "cells": spaces.Box(0, 1, (NODES, FEATURES), np.float32),
            "globals": spaces.Box(0, 1, (2,), np.float32),
        }
        if side == ToySide.chaser:
            parts["privileged"] = spaces.Dict({"home": spaces.Box(0, 1, (NODES,), np.float32)})
        return spaces.Dict({"observation": spaces.Dict(parts), "action_mask": spaces.Box(0, 1, (NODES,), np.int8)})
