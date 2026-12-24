from itertools import chain
from pathlib import Path

import numpy as np
from torch import nn

from whitechapel.agents.checkpoint import Checkpoint
from whitechapel.core.game import Game
from whitechapel.core.returns import explainedShare
from whitechapel.probes.critic_options import CriticOptions
from whitechapel.probes.critic_result import CriticResult
from whitechapel.probes.fresh_comparison import FreshComparison
from whitechapel.probes.fresh_critic import freshComparison
from whitechapel.probes.learner import Learner
from whitechapel.probes.learner_critic import LearnerCritic
from whitechapel.probes.run_rewards import runRewards
from whitechapel.probes.trained_player import trainedPlayer
from whitechapel.telemetry.probe import Probe
from whitechapel.telemetry.probe_context import ProbeContext
from whitechapel.telemetry.probe_registry import PROBES


@PROBES.register("critic")
class Critic(Probe):
    """How much of the learner's returns its critic explains, at its own
    positions: 1 - Var(returns - values) / Var(returns); with `fresh`, next to
    a new critic trained on half the trace.

    The learner's checkpoint holds its critic; every game is played again with
    its run's reward settings (probes/run_rewards.py), the critic judges each of
    the learner's positions, and each position's return is the learner's
    rewards from there on, discounted by its run's gamma (core/returns.py).
    With `fresh`, a new critic of
    the same shape learns those returns on every other game, and both are
    judged on the rest (probes/fresh_critic.py)."""

    options = CriticOptions
    result = CriticResult

    def measure(self, context: ProbeContext) -> CriticResult:
        learner = Learner.of(context.trace, context.game)
        network = trainedPlayer(context, learner.side, learner.spec, probe=self.name)
        checkpoint = Checkpoint.load(network.path)
        settings = runRewards(context.game, network)
        gamma = settings.gamma(learner.side)
        judge = LearnerCritic(learner.side, _critic(context.game, checkpoint, network.path), settings, gamma)
        keep = self.settings.fresh
        games = [judge.judged(context, row, observations=keep) for row in context.trace.games]
        values = list(chain.from_iterable(judged.values for judged in games))
        returns = list(chain.from_iterable(judged.returns for judged in games))
        fresh = (
            freshComparison(context.game, learner.side, checkpoint, games, self.settings)
            if keep
            else FreshComparison(0, None, None)
        )
        return CriticResult(
            **self.resultFields(context),
            side=learner.side.value,
            learner=learner.spec,
            gamma=gamma,
            positions=len(values),
            explained=explainedShare(values, returns),
            meanValue=float(np.mean(values)) if values else 0.0,
            meanReturn=float(np.mean(returns)) if returns else 0.0,
            heldOut=fresh.positions,
            freshExplained=fresh.fresh,
            runExplainedHeldOut=fresh.run,
        )


def _critic(game: Game, checkpoint: Checkpoint, path: Path) -> nn.Module:
    """The checkpoint's critic, ready to judge; ValueError if it can't be rebuilt."""
    try:
        _, critic = checkpoint.networks(game)
    except (RuntimeError, KeyError) as e:  # an older critic, of other inputs
        raise ValueError(f"{path}'s critic can't be rebuilt: {e}") from e
    return critic.eval()
