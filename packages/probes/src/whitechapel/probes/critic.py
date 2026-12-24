import numpy as np
import torch
from torch import nn

from whitechapel.agents.checkpoint import Checkpoint
from whitechapel.agents.networks.tensors import batch
from whitechapel.core.game import Game
from whitechapel.core.returns import discountedReturns, explainedShare
from whitechapel.core.reward_settings import RewardSettings
from whitechapel.core.side import Side
from whitechapel.probes.critic_result import CriticResult
from whitechapel.probes.learner import Learner
from whitechapel.probes.run_rewards import runRewards
from whitechapel.probes.trained_player import trainedPlayer
from whitechapel.telemetry.game_row import GameRow
from whitechapel.telemetry.probe import Probe
from whitechapel.telemetry.probe_context import ProbeContext
from whitechapel.telemetry.probe_registry import PROBES
from whitechapel.telemetry.trace_positions import positions


@PROBES.register("critic")
class Critic(Probe):
    """How much of the learner's returns its critic explains, at its own
    positions: 1 - Var(returns - values) / Var(returns).

    The learner's checkpoint holds its critic; every game is played again with
    its run's reward settings (probes/run_rewards.py), the critic judges each of
    the learner's positions, and each position's return is the learner's
    rewards from there on, discounted by its run's gamma, as a run's
    diagnostics measure it (core/returns.py)."""

    result = CriticResult

    def measure(self, context: ProbeContext) -> CriticResult:
        learner = Learner.of(context.trace, context.game)
        network = trainedPlayer(context, learner.side, learner.spec, probe=self.name)
        critic = _critic(context.game, network.path)
        settings = runRewards(context.game, network)
        gamma = settings.gamma(learner.side)
        values: list[float] = []
        returns: list[float] = []
        for row in context.trace.games:
            gameValues, rewards = _judged(context, row, learner.side, critic, settings)
            values += gameValues
            returns += discountedReturns(rewards, gamma)
        return CriticResult(
            **self.resultFields(context),
            side=learner.side.value,
            learner=learner.spec,
            gamma=gamma,
            positions=len(values),
            explained=explainedShare(values, returns),
            meanValue=float(np.mean(values)) if values else 0.0,
            meanReturn=float(np.mean(returns)) if returns else 0.0,
        )


def _critic(game: Game, path) -> nn.Module:
    """The checkpoint's critic, ready to judge; ValueError if it can't be rebuilt."""
    try:
        _, critic = Checkpoint.load(path).networks(game)
    except (RuntimeError, KeyError) as e:  # an older critic, of other inputs
        raise ValueError(f"{path}'s critic can't be rebuilt: {e}") from e
    return critic.eval()


def _judged(
    context: ProbeContext, row: GameRow, side: Side, critic: nn.Module, settings: RewardSettings
) -> tuple[list[float], list[float]]:
    """One game: the critic's value at each of the side's positions, and the
    side's reward from each of its decisions to its next (the steps between)."""
    values: list[float] = []
    rewards: list[float] = []
    env = None
    for position in positions(context, row, rewards=settings):
        env = position.env
        if rewards:
            rewards[-1] += env.rewards[side]  # the step before's
        if position.side == side:
            values.append(_value(critic, env.observe(side)))
            rewards.append(0.0)
    if env is not None and rewards:
        rewards[-1] += env.rewards[side]  # the last step's
    return values, rewards


def _value(critic: nn.Module, observation: dict) -> float:
    with torch.no_grad():
        return float(critic(batch(observation)).squeeze())
