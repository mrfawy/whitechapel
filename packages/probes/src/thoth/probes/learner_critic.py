from dataclasses import dataclass

import numpy as np
import torch
from torch import nn

from thoth.agents.networks.tensors import batch
from thoth.core.represented_side import RepresentedSide
from thoth.core.returns import discountedReturns
from thoth.core.reward_settings import RewardSettings
from thoth.core.side import Side
from thoth.probes.judged_game import JudgedGame
from thoth.telemetry.game_row import GameRow
from thoth.telemetry.probe_context import ProbeContext
from thoth.telemetry.trace_positions import positions


@dataclass(frozen=True)
class LearnerCritic:
    """A learner's critic judging its positions in traced games (the `critic`
    probe): its critic (eval mode), read through the learner's representations,
    and its run's reward settings and gamma, which its returns follow."""

    critic: nn.Module
    represented: RepresentedSide
    rewards: RewardSettings
    gamma: float

    def judged(self, context: ProbeContext, row: GameRow, side: Side, *, observations: bool = False) -> JudgedGame:
        """One game: the critic's value at each of the positions of `side`
        (the seat the learner played), the discounted return from each (the
        side's rewards from each of its decisions to its next, the steps
        between included), and, with `observations`, a copy of its
        observation there (for a fresh critic)."""
        values: list[float] = []
        rewards: list[float] = []
        seen: list[dict] = []
        env = None
        for position in positions(context, row, reads=self.represented.reads, rewards=self.rewards):
            env = position.env
            if rewards:
                rewards[-1] += env.rewards[side]  # the step before's
            if position.side != side:
                continue
            observation = self.represented.trainingObserved(env, side).observation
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
