from dataclasses import dataclass

import numpy as np
import torch
from torch import nn

from whitechapel.agents.networks.tensors import batch
from whitechapel.core.returns import discountedReturns
from whitechapel.core.reward_settings import RewardSettings
from whitechapel.core.side import Side
from whitechapel.probes.judged_game import JudgedGame
from whitechapel.telemetry.game_row import GameRow
from whitechapel.telemetry.probe_context import ProbeContext
from whitechapel.telemetry.trace_positions import positions


@dataclass(frozen=True)
class LearnerCritic:
    """A learner's critic judging its positions in traced games (the `critic`
    probe): the learner's side, its critic (eval mode), and its run's reward
    settings and gamma, which its returns follow."""

    side: Side
    critic: nn.Module
    rewards: RewardSettings
    gamma: float

    def judged(self, context: ProbeContext, row: GameRow, *, observations: bool = False) -> JudgedGame:
        """One game: the critic's value at each of the side's positions, the
        discounted return from each (the side's rewards from each of its
        decisions to its next, the steps between included), and, with
        `observations`, a copy of its observation there (for a fresh critic)."""
        side = self.side
        values: list[float] = []
        rewards: list[float] = []
        seen: list[dict] = []
        env = None
        for position in positions(context, row, rewards=self.rewards):
            env = position.env
            if rewards:
                rewards[-1] += env.rewards[side]  # the step before's
            if position.side != side:
                continue
            observation = env.observe(side)
            values.append(self.value(observation))
            rewards.append(0.0)
            if observations:
                seen.append(copied(observation))
        if env is not None and rewards:
            rewards[-1] += env.rewards[side]  # the last step's
        return JudgedGame(values, discountedReturns(rewards, self.gamma), seen)

    def value(self, observation: dict) -> float:
        """The critic's value of one observation."""
        with torch.no_grad():
            return float(self.critic(batch(observation)).squeeze())


def copied(observation: dict) -> dict:
    """An observation's arrays copied as float32, so the env's next step changes none of them."""
    return {
        key: copied(part) if isinstance(part, dict) else np.array(part, dtype=np.float32)
        for key, part in observation.items()
    }
