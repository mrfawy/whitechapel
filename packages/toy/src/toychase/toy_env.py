"""The toy game as a turn-based PettingZoo (AEC) environment, the runner first.

Each side's view (`sideView`): the runner knows its home, the chaser the
runner's trail and not the home. The observations are the toy's own
representations' (runner_representation.py, chaser_representation.py,
chaser_critic.py: the chaser's critic also reads where home is).

Actions: one per node, move there; legal are the neighbours and staying, and
the runner may not step onto the chaser. An illegal action raises ValueError.
The PettingZoo bookkeeping and the rewards are TurnBasedEnv's
(core/turn_based_env.py): this module says the rules.

trail: the env keeps the runner's last nodes only when someone reads them (the
chaser's representation, the tracker bot); without it the chaser's view
raises, as an optional part that isn't running must.
"""

import random
from typing import Any

import numpy as np

from thoth.core.episode_end import EpisodeEnd
from thoth.core.turn_based_env import TurnBasedEnv
from toychase.chaser_view import ChaserView
from toychase.runner_view import RunnerView
from toychase.toy_board import DISTANCES, HOMES, LONGEST, NODES, ROUNDS, neighbours
from toychase.toy_rewards import HOME, NO_SHAPING, PURSUIT, ToyRewards
from toychase.toy_side import ToySide

TRAIL = "trail"  # the optional part: the runner's last nodes
TRAIL_LENGTH = 3
CATCH = "catch"  # the share of games the chaser ends by landing on the runner


class ToyEnv(TurnBasedEnv[ToySide]):
    metadata = {**TurnBasedEnv.metadata, "name": "toy_chase_v0"}

    def __init__(self, rounds: int = ROUNDS["full"], *, trail: bool = False, rewards: ToyRewards | None = None):
        self.rewardConfig = rewards or ToyRewards()
        super().__init__((ToySide.runner, ToySide.chaser), self.rewardConfig)
        self.rounds = rounds
        self.keepsTrail = trail
        self.positions: dict[ToySide, int] = {}
        self.home = HOMES[0]
        self.round = 0
        self.trail: list[int] = []  # newest first
        self.toMove = ToySide.runner

    # ---------- the rules (TurnBasedEnv) ----------

    def newGame(self, seed: int) -> None:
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

    def sideView(self, side: ToySide) -> RunnerView | ChaserView:
        """What the side knows: the runner, its home; the chaser, the runner's
        trail (which the env keeps only when someone reads it)."""
        own, other = self.positions[side], self.positions[side.opponent]
        if side == ToySide.runner:
            return RunnerView(own, other, self.home, self.clock())
        return ChaserView(own, other, tuple(self.trailNodes()), self.clock())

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

    def clock(self) -> np.ndarray:
        """The share of the rounds left, and the episode's length as a share of the full game's."""
        return np.array([(self.rounds - self.round) / self.rounds, self.rounds / ROUNDS["full"]], np.float32)
