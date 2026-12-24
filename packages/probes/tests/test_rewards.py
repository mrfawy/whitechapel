"""The rewards probe (probes/rewards.py): each side's reward per game by its
parts, paid with the learner's run's reward settings."""

from collections import Counter

import pytest

from packages.probes.tests.toy_traces import network, recorded
from whitechapel.agents.checkpoint import Checkpoint
from whitechapel.probes.rewards import Rewards
from whitechapel.probes.trace_context import TraceContext
from whitechapel.telemetry.no_options import NoOptions
from whitechapel.toy.toy_rewards import HOME, PURSUIT, ToyRewards
from whitechapel.toy.toy_side import ToySide

REWARDS = Rewards(NoOptions())
SHAPED = ToyRewards(runnerShaper=HOME, chaserShaper=PURSUIT)


def evaluated(tmp_path, rewards: ToyRewards | None = None):
    runner = network(tmp_path / "evaluations" / "2.pt", ToySide.runner, rewards=rewards)
    games = [{ToySide.runner: runner, ToySide.chaser: "random"}, {ToySide.runner: runner, ToySide.chaser: "greedy"}]
    return runner, recorded(tmp_path / "traces" / "eval-2", games)


def test_the_outcomes_are_the_winners_and_the_shaping_adds_up_to_zero(tmp_path):
    _, trace = evaluated(tmp_path, SHAPED)
    result = REWARDS.measure(TraceContext.of(trace))
    wins = Counter(game.winner for game in trace.games)
    games = len(trace.games)
    assert result.perSide["runner"]["outcome"] == pytest.approx((wins["runner"] - wins["chaser"]) / games)
    assert result.perSide["chaser"]["outcome"] == pytest.approx((wins["chaser"] - wins["runner"]) / games)
    assert all(parts["shaping"] == pytest.approx(0.0, abs=1e-9) for parts in result.perSide.values())
    assert result.perSide["runner"]["shapingMoved"] > 0  # the run's shaping, home, paid on the way
    assert result.rewards["runnerShaper"] == HOME


def test_without_shaping_in_the_run_nothing_is_shaped(tmp_path):
    _, trace = evaluated(tmp_path)
    result = REWARDS.measure(TraceContext.of(trace))
    assert all(parts["shapingMoved"] == 0 for parts in result.perSide.values())
    assert result.numbers()["runner:events"] == 0


def test_the_learners_means_are_kept_per_opponent(tmp_path):
    runner, trace = evaluated(tmp_path, SHAPED)
    result = REWARDS.measure(TraceContext.of(trace))
    assert (result.side, result.learner) == ("runner", runner)
    assert list(result.perOpponent) == ["random", "greedy"]
    byOpponent = Counter(game.players["chaser"] for game in trace.games if game.winner == "runner")
    played = Counter(game.players["chaser"] for game in trace.games)
    for spec, parts in result.perOpponent.items():
        assert parts["outcome"] == pytest.approx((2 * byOpponent[spec] - played[spec]) / played[spec])


def test_a_learner_whose_checkpoint_records_no_run_is_refused(tmp_path):
    path = tmp_path / "evaluations" / "2.pt"
    runner = network(path, ToySide.runner)
    checkpoint = Checkpoint.load(path)
    checkpoint.meta.pop("config")
    checkpoint.save(path)
    trace = recorded(tmp_path / "traces" / "eval-2", [{ToySide.runner: runner, ToySide.chaser: "random"}])
    with pytest.raises(ValueError, match="records no run's reward settings"):
        REWARDS.measure(TraceContext.of(trace))
