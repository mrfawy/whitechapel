"""The critic probe (probes/critic.py): how much of the learner's returns its
critic explains at its positions."""

import pytest

from packages.probes.tests.toy_traces import network, recorded
from whitechapel.core.returns import discountedReturns
from whitechapel.probes.critic import Critic
from whitechapel.probes.critic_options import CriticOptions
from whitechapel.probes.trace_context import TraceContext
from whitechapel.toy.toy_rewards import HOME, ToyRewards
from whitechapel.toy.toy_side import ToySide

CRITIC = Critic(CriticOptions())
SEEDS = tuple(range(3, 23))  # 20 games: 10 to train a fresh critic on, 10 to judge both on


def evaluated(tmp_path, seeds=SEEDS):
    """A trace of a runner's network (its run's rewards shaped) against the chaser's bots in turn."""
    runner = network(tmp_path / "evaluations" / "2.pt", ToySide.runner, rewards=ToyRewards(runnerShaper=HOME))
    games = [{ToySide.runner: runner, ToySide.chaser: "random"}, {ToySide.runner: runner, ToySide.chaser: "greedy"}]
    return recorded(tmp_path / "traces" / "eval-2", games, seeds)


def test_a_critic_is_judged_at_every_position_of_its_learner(tmp_path):
    trace = evaluated(tmp_path, seeds=(3, 11, 17, 29))
    result = CRITIC.measure(TraceContext.of(trace))
    assert result.positions == sum(decision.side == "runner" for decision in trace.decisions)
    assert result.gamma == ToyRewards().gammaRunner
    assert result.explained is not None and result.explained <= 1
    assert result.numbers()["positions"] == result.positions
    assert (result.heldOut, result.freshExplained, result.runExplainedHeldOut) == (0, None, None)  # not asked


def test_a_fresh_critic_learns_on_every_other_game_and_both_are_judged_on_the_rest(tmp_path):
    trace = evaluated(tmp_path)
    fresh = Critic.withSettings(["--fresh", "--epochs", "5", "--seed", "1"])
    result = fresh.measure(TraceContext.of(trace))
    heldOut = [row for row in trace.games if row.game % 2 == 1]
    assert result.heldOut == sum(len(trace.decisionsOf(row)) for row in heldOut) - _chasers(trace, heldOut)
    assert result.freshExplained is not None and result.runExplainedHeldOut is not None
    assert result.freshExplained <= 1 and result.runExplainedHeldOut <= 1
    assert {"freshExplained", "runExplainedHeldOut"} <= set(result.numbers())
    assert "a fresh critic trained on the other half explains" in result.text()
    again = fresh.measure(TraceContext.of(trace))
    assert again.freshExplained == result.freshExplained  # the same for its seed
    other = Critic.withSettings(["--fresh", "--epochs", "5", "--seed", "2"]).measure(TraceContext.of(trace))
    assert other.freshExplained != result.freshExplained and other.runExplainedHeldOut == result.runExplainedHeldOut


def _chasers(trace, rows) -> int:
    """The chaser's decisions in these games."""
    return sum(sum(decision.side == "chaser" for decision in trace.decisionsOf(row)) for row in rows)


def test_returns_are_each_decisions_rewards_from_there_on_discounted():
    assert discountedReturns([0.0, 0.5, 1.0], 0.5) == pytest.approx([0.5, 1.0, 1.0])
