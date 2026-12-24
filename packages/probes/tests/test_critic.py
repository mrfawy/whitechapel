"""The critic probe (probes/critic.py): how much of the learner's returns its
critic explains at its positions."""

import pytest

from packages.probes.tests.toy_traces import network, recorded
from whitechapel.core.returns import discountedReturns
from whitechapel.probes.critic import Critic
from whitechapel.probes.trace_context import TraceContext
from whitechapel.telemetry.no_options import NoOptions
from whitechapel.toy.toy_rewards import HOME, ToyRewards
from whitechapel.toy.toy_side import ToySide

CRITIC = Critic(NoOptions())


def test_a_critic_is_judged_at_every_position_of_its_learner(tmp_path):
    runner = network(tmp_path / "evaluations" / "2.pt", ToySide.runner, rewards=ToyRewards(runnerShaper=HOME))
    games = [{ToySide.runner: runner, ToySide.chaser: "random"}, {ToySide.runner: runner, ToySide.chaser: "greedy"}]
    trace = recorded(tmp_path / "traces" / "eval-2", games)
    result = CRITIC.measure(TraceContext.of(trace))
    assert result.positions == sum(decision.side == "runner" for decision in trace.decisions)
    assert result.gamma == ToyRewards().gammaRunner
    assert result.explained is not None and result.explained <= 1
    assert result.numbers()["positions"] == result.positions


def test_returns_are_each_decisions_rewards_from_there_on_discounted():
    assert discountedReturns([0.0, 0.5, 1.0], 0.5) == pytest.approx([0.5, 1.0, 1.0])
